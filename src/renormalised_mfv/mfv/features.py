"""Full-path, batched and streaming evaluation of trees on a scheme."""
from __future__ import annotations

import copy
from fractions import Fraction
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from ..bphz import BPHZ, INT, XI, EvaluationPlan, Scheme, field_names, name
from ..symbols import Tree, check_trees
from .product_rule import gradient_factors, gradient_product

INITIAL = "u0"                                   # the field that build(W, U0) carries by the heat flow of the scheme


class Features:
    """The channels ``trees`` on a scheme, raw or renormalized. ``from_grid`` makes one from a grid.

    ``build(W, U0)`` takes cumulative noise W [B, T, *shape] with W[:, 0] = 0 and the initial condition [*shape]
    or [B, *shape]. It returns [B, T, *shape, C] in the order of
    ``names``. W is multiplied by ``scale``, the noise amplitude that the variance of the scheme includes; leave
    it at 1 when W already carries the amplitude.

    ``noise_degree`` is the degree of the noise; the heat kernel and the fields have degree 2. ``taylor`` is that
    of BPHZ. ``product_rule`` evaluates I[(Dx F)(Dx G)] as product_rule.py describes, with diffusion coefficient
    ``eps``, for data made by a Hopf-Cole solver.
    """

    def __init__(self, trees: Sequence[Tree], scheme: Scheme, *, noise_degree: Fraction, scale: float = 1.0,
                 taylor: str = "raise", product_rule: bool = False, eps: float = 1.0,
                 dtype: torch.dtype = torch.float64) -> None:
        if not np.isfinite(scale):
            raise ValueError("scale must be finite.")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Features require torch.float32 or torch.float64.")
        if dtype != torch.float64 and scheme.variance is not None:
            raise ValueError("Use float64 with a noise law. Cast the result.")
        trees = check_trees(trees, scheme.dim)
        self.scheme, self.scale, self.eps, self.dtype = scheme, float(scale), eps, dtype
        self.names = tuple(str(tree) for tree in trees)
        self.trees = [tree.edges for tree in trees]
        self.fields = sorted(set().union(*map(field_names, self.trees)))
        self.degrees = {XI: Fraction(noise_degree), INT: Fraction(2), **{field: Fraction(2) for field in self.fields}}
        self.bphz = BPHZ(scheme, self.degrees, taylor=taylor)
        self._plans: dict = {}
        self._law_checked = scheme.basis is None         # set once W has been found in the span of the noise
        self._gradient: dict[int, tuple] = {}            # channel -> tree evaluated by the product rule
        if product_rule:
            if scheme.dim != 1 or scheme.variance is None:
                raise ValueError("The product rule needs a 1D scheme with a noise law.")
            self._gradient = {i: tree for i, tree in enumerate(self.trees) if gradient_factors(tree)}
        self._direct = [i for i in range(len(self.trees)) if i not in self._gradient]

    # ------------------------------------------------------------------ inputs
    def _check_law(self, W: Any) -> None:
        """Once, before the first renormalized values: W must lie in the span of the noise that the scheme
        declares, or the counterterms are those of another noise."""
        if self._law_checked:
            return
        single = str(getattr(W, "dtype", "")).endswith("float32")
        sample = torch.as_tensor(W[:8]).detach().to("cpu", torch.float64)
        if sample.ndim != 2 + self.scheme.dim or tuple(sample.shape[2:]) != self.scheme.shape:
            return                                       # build reports the shape
        inside = sample
        for axis, basis in enumerate(self.scheme.basis, start=2):
            projector = torch.linalg.pinv(basis) @ basis
            inside = torch.movedim(torch.movedim(inside, axis, -1) @ projector, -1, axis)
        size = float(sample.norm())
        if size == 0:
            return
        residual = float((sample - inside).norm()) / size
        if residual > (1e-4 if single else 1e-8):
            repeated = [axis for axis in range(self.scheme.dim) if torch.equal(
                sample.select(axis + 2, 0), sample.select(axis + 2, -1))]
            hint = "" if not repeated else (
                f" Along spatial axis {repeated[0]} the last point repeats the first: a periodic grid holds each "
                "point once, so drop the last point of that axis from the grid, W and U0; or, if the solver of "
                "the data wraps over all stored points, give the period of the generator's noise.")
            raise ValueError(
                f"W is not in the span of the noise that this scheme declares (relative residual {residual:.1e}): "
                f"truncation and period must be those of the data generator.{hint}")
        self._law_checked = True

    def _tensor(self, value: Any, device: torch.device | str | None = None) -> Tensor:
        if isinstance(value, np.ndarray) and not value.flags.writeable:
            value = value.copy()
        return torch.as_tensor(value, dtype=self.dtype, device=device)

    def rates(self, W: Any) -> Tensor:
        """The noise rates [B, T, *shape] of cumulative noise W, zero on the silent slice of the scheme."""
        W = self._tensor(W) * self.scale
        zero = torch.zeros_like(W[:, :1])
        rates = torch.diff(W, dim=1) / self.scheme.dt
        return torch.cat((rates, zero) if self.scheme.lag else (zero, rates), dim=1)

    def _paths(self, U0: Any, fields: Mapping[str, Any] | None, device: torch.device | str) -> dict[str, Tensor]:
        """{name: path [B or 1, T, *shape]} of the fields given as an initial condition and as paths."""
        grid = (self.scheme.T,) + self.scheme.shape
        fields = dict(fields or {})
        unknown = set(fields) - set(self.fields)
        if unknown:
            raise ValueError(f"Unknown fields {sorted(unknown)}; the trees hold {self.fields}.")
        if U0 is not None and INITIAL in fields:
            raise ValueError(f"Give {INITIAL} either as U0 or in fields, not both.")
        paths = {}
        for field, value in fields.items():
            path = self._tensor(value, device)
            paths[field] = path if path.ndim == len(grid) + 1 else torch.broadcast_to(path, grid)[None]
        if U0 is not None and INITIAL in self.fields:
            u0 = self._tensor(U0, device)
            paths[INITIAL] = self.scheme.initial(u0 if u0.ndim == len(grid) else torch.broadcast_to(u0, grid[1:])[None])
        return paths

    def condition_on(self, U0: Any = None, fields: Mapping[str, Any] | None = None) -> Features:
        """Features whose counterterms are conditioned on fixed fields: an initial condition U0 [*shape] and paths
        ``fields`` {name: [T, *shape]}. Needed when a counterterm involves a field; ``build`` then uses these
        fields and takes no others in their place."""
        paths = self._paths(U0, fields, "cpu")
        if any(len(path) != 1 for path in paths.values()):
            raise ValueError("Counterterms are conditioned on one path per field, not one per sample.")
        other = copy.copy(self)
        other.bphz = BPHZ(self.scheme, self.degrees, fields={**self.bphz.fields, **paths}, taylor=self.bphz.taylor)
        if not self.bphz.conditioned:                    # counterterms found so far involve no field
            other.bphz.counterterms = dict(self.bphz.counterterms)
            other.bphz._linear_moments = self.bphz._linear_moments
        other._plans = {}
        return other

    # ------------------------------------------------------------------ building
    def _plan(self, renormalized: bool, device: torch.device | str) -> EvaluationPlan:
        key = (renormalized, torch.device(device))
        if key not in self._plans:
            trees = [self.trees[i] for i in self._direct]
            self._plans[key] = self.bphz.plan(trees, renormalized=renormalized, device=device)
        return self._plans[key]

    def build(self, W: Any, U0: Any = None, *, renormalized: bool = True,
              fields: Mapping[str, Any] | None = None) -> Tensor:
        """Evaluate one differentiable batch on the device of W."""
        scheme = self.scheme
        if renormalized:
            self._check_law(W)
        rates = self.rates(W)
        grid = (scheme.T,) + scheme.shape
        if tuple(rates.shape[1:]) != grid:
            raise ValueError(f"Expected noise of shape [batch, {grid}], received {tuple(rates.shape)}.")
        fixed = self.bphz.fields
        paths = self._paths(U0, fields, rates.device)
        if set(paths) & set(fixed):
            raise ValueError(f"The fields {sorted(set(paths) & set(fixed))} are fixed by condition_on.")
        paths.update((field, path.to(rates.device)) for field, path in fixed.items())
        if INITIAL in self.fields and INITIAL not in paths:
            paths[INITIAL] = torch.zeros((1,) + grid, dtype=self.dtype, device=rates.device)
        missing = set(self.fields) - set(paths)
        if missing:
            raise ValueError(f"Missing the paths of the fields {sorted(missing)}.")
        values = dict(zip(self._direct, self._plan(renormalized, rates.device).evaluate(rates, paths)))
        for channel, tree in self._gradient.items():
            values[channel] = gradient_product(self.bphz, self.eps, tree, rates, paths, renormalized=renormalized)
        shape = (len(rates),) + grid                     # a channel of shared fields has batch 1
        return torch.stack([values[channel].expand(shape) for channel in range(len(self.names))], dim=-1)

    def build_batches(self, W: Any, U0: Any = None, *, batch_size: int = 100, device: torch.device | str = "cpu",
                      renormalized: bool = True,
                      fields: Mapping[str, Any] | None = None) -> Tensor:
        """``build`` in chunks of ``batch_size`` samples on ``device``, without gradients; the result is on the
        CPU. U0 [N, *shape] and fields [N, T, *shape] are per sample, anything smaller is shared."""
        samples, grid = len(W), (self.scheme.T,) + self.scheme.shape
        if batch_size < 1 or samples < 1:
            raise ValueError("A nonempty sample batch and positive batch_size are required.")

        def chunk(value: Any, part: slice, ndim: int) -> Any:
            return value[part] if value is not None and np.ndim(value) == ndim and len(value) == samples else value

        if renormalized:
            self._check_law(W)                           # before the chunks are cast to the features' dtype
        result = torch.empty((samples,) + grid + (len(self.names),), dtype=self.dtype)
        with torch.no_grad():
            for first in range(0, samples, batch_size):
                part = slice(first, first + batch_size)
                result[part] = self.build(
                    self._tensor(W[part], device), chunk(U0, part, len(grid)), renormalized=renormalized,
                    fields={field: chunk(value, part, len(grid) + 1) for field, value in (fields or {}).items()})
        return result

    def build_from_increments(self, increments: Iterable[Any], U0: Any = None, *, batch: int, save_every: int = 1,
                              device: torch.device | str = "cpu", arms: Sequence[str] = ("raw", "renormalized"),
                              ) -> tuple[dict[str, Tensor], Tensor]:
        """Stream T-1 noise increments [B, *shape], keeping every ``save_every``-th time slice.

        Returns ({arm: [B, saved, *shape, C]}, cumulative noise [B, saved, *shape]). Only the integrals of the
        current slice are held in memory. The initial condition is the only field a stream takes.
        """
        scheme, arms = self.scheme, tuple(arms)
        if self._gradient:
            raise NotImplementedError("A stream cannot apply the product rule. Use build.")
        if not arms or set(arms) - {"raw", "renormalized"}:
            raise ValueError("Request raw and/or renormalized features.")
        if batch < 1 or save_every < 1 or (scheme.T - 1) % save_every:
            raise ValueError("Use a positive batch and a positive save_every dividing the step count.")
        if set(self.fields) - {INITIAL}:
            raise NotImplementedError("A stream takes only the initial condition as a field. Use build.")
        plans = {arm: self._plan(arm == "renormalized", device) for arm in arms}
        if "renormalized" in plans and self.bphz.conditioned:
            raise NotImplementedError("A stream cannot use counterterms that depend on a field. Use build.")
        states: dict = {arm: {} for arm in plans}
        shape = (batch,) + scheme.shape
        saved = (batch, 1 + (scheme.T - 1) // save_every) + scheme.shape
        outputs = {arm: torch.empty(saved + (len(self.names),), device=device, dtype=self.dtype)
                   for arm in plans}
        noise = torch.empty(saved, device=device, dtype=self.dtype)
        zero = torch.zeros(shape, device=device, dtype=self.dtype)
        cumulative = zero
        fields: dict[str, Tensor] = {}
        if INITIAL in self.fields:
            u0 = zero[:1] if U0 is None else self._tensor(U0, device)
            fields[INITIAL] = u0 if u0.ndim == len(shape) else torch.broadcast_to(u0, scheme.shape)[None]
        iterator = iter(increments)
        for n in range(scheme.T):
            delta = zero
            if n != scheme.silent_slice:
                increment = next(iterator, None)
                if increment is None or tuple(increment.shape) != shape:
                    raise ValueError(f"Expected an increment of shape {shape} at time slice {n}.")
                delta = torch.as_tensor(increment, device=device, dtype=self.dtype)
            if not scheme.lag:
                cumulative = cumulative + delta
            rates = delta * self.scale / scheme.dt
            if n % save_every == 0:
                noise[:, n // save_every] = cumulative
            for arm, plan in plans.items():
                values = plan.evaluate_frame(n, rates, fields, states[arm])
                if n % save_every == 0:
                    for channel, value in enumerate(values):
                        outputs[arm][:, n // save_every, ..., channel] = value
            if scheme.lag:
                cumulative = cumulative + delta
            if fields and n + 1 < scheme.T:
                fields[INITIAL] = scheme.step(fields[INITIAL])
        if next(iterator, None) is not None:
            raise ValueError(f"Expected exactly {scheme.T - 1} increments.")
        return outputs, noise

    # ------------------------------------------------------------------ diagnostics
    def index(self, channel: Tree | str) -> int:
        """Position of a channel, given as a tree or its name: values[..., features.index(psi**2)]."""
        if str(channel) not in self.names:
            raise KeyError(f"{channel} is not a channel; the channels are {', '.join(self.names)}.")
        return self.names.index(str(channel))

    @property
    def linear_variance_grid(self) -> Tensor:
        """[T, *shape]: the variance of I[xi] at each point."""
        if self.scheme.variance is None:
            raise ValueError("The variance requires a noise law.")
        return self.bphz.linear_variance().expand((self.scheme.T,) + self.scheme.shape)

    def subtracted_expectations(self) -> dict[str, np.ndarray]:
        """{tree name: [T, *shape]} the expectation subtracted at every divergent tree met so far (minus its
        counterterm)."""
        full = (self.scheme.T,) + self.scheme.shape
        return {name(rho): (-c).expand(full).numpy().copy()
                for rho, c in self.bphz.counterterms.items() if c is not None}
