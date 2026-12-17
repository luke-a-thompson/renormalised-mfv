"""Full-path, batched and streaming evaluation of named feature trees."""
from __future__ import annotations

import numpy as np
import torch

from ..bphz import BPHZ, INT, XI, integral, noises, product, xi
from ..bphz.moments import linear_moments
from .product_rule import gradient_factors, gradient_product
from .schemes import _uniform_spacing, scheme_1d, scheme_2d, scheme_lattice


class Features:
    """Evaluate the output channels of a graph on a scheme, raw or renormalized.

    The graph supplies ordered ``output_names`` and ``to_trees(dim)`` returning
    named trees and degrees. It can specify an ``initial_field`` for U0 and
    ``external_values`` for other deterministic fields.

    ``build(W, U0)`` takes cumulative noise W [B, T, *shape] (unscaled, W[:, 0] = 0) and the initial
    condition [B, *shape] or [*shape]; with ``diff=False`` W holds the rates instead. Returns [B, T, *shape, C]
    in the order of ``names`` (default float64). The scheme supplies the amplitude. Set ``input_scaled=True`` when W
    already carries that amplitude, as in the lattice generator.
    """

    @classmethod
    def from_grid(cls, graph, T, X, Y=None, *other_axes, noise_truncation=None, noise_scale, noise_law=None, eps=1.0,
                  boundary="P", ic_boundary=None, noise_domain_lengths=None, input_scaled=False, taylor="raise",
                  method="nors", substeps=None, hopf_cole=False, dtype=torch.float64):
        """Bind a graph to its time and space axes. The graph selects the derivative stencil.

        Lattice graphs use a periodic implicit step on the supplied axes, with one
        independent noise per cell. The Phi43 graph defaults to this law.

        Generic 1D graphs need an explicit 'white' or 'kpz' law. The KPZ graph defaults to 'kpz'.
        The 2D stencil is periodic with cylindrical white noise. Supply original domain lengths on
        spatially subsampled grids (one number in 1D or a pair in 2D).

        ``method`` selects the discretization. 'nors' is that of the published NORS runs and ignores the solver.
        'stabilised' follows the solver of the data: ``substeps`` implicit steps between two stored times, products read at
        the previous time, the same boundary for the initial condition, and for ``hopf_cole`` data the product rule of
        product_rule.py. renormalised_mfv.mfv.solver.read_solver returns both solver arguments for a data file.
        """
        if method not in ("nors", "stabilised"):
            raise ValueError("method must be 'nors' or 'stabilised'.")
        if method == "nors":
            substeps, hopf_cole = None, False
        elif substeps is None:
            raise ValueError("method='stabilised' needs substeps, the solver steps between two stored times.")
        elif ic_boundary not in (None, boundary):
            raise ValueError("method='stabilised' uses one boundary condition.")
        else:
            ic_boundary = boundary
        mode = getattr(graph, "derivative_mode", 0)
        if noise_law is None:
            noise_law = getattr(graph, "default_noise_law", None)
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Features require torch.float32 or torch.float64.")
        if dtype != torch.float64 and (noise_truncation is not None or noise_law == "lattice"):
            raise ValueError("Use float64 with a declared noise law. Cast after evaluation with output_dtype.")
        if noise_law == "lattice":
            if noise_truncation is not None or noise_domain_lengths is not None:
                raise ValueError("The lattice law uses the full grid without basis truncation or domain overrides.")
            if boundary != "P" or ic_boundary not in (None, "P"):
                raise ValueError("The implicit lattice scheme requires periodic boundaries.")
            T = np.asarray(T).ravel()
            axes = tuple(np.asarray(g).ravel() for g in ((X,) if Y is None else (X, Y, *other_axes)))
            scheme = scheme_lattice(tuple(map(len, axes)), tuple(map(_uniform_spacing, axes)),
                                    _uniform_spacing(T), len(T) - 1, sigma=noise_scale, eps=eps,
                                    substeps=1 if substeps is None else substeps)
        elif other_axes:
            raise ValueError("For higher-dimensional grids specify the lattice law or supply a Scheme.")
        elif Y is None:
            if noise_truncation is not None and noise_law is None:
                raise ValueError("Specify noise_law='white' or 'kpz' for a generic 1D graph.")
            if ic_boundary is None:
                ic_boundary = getattr(graph, "default_ic_boundary", None) or "D"
            scheme = scheme_1d(T, X, noise_truncation=noise_truncation, noise_law=noise_law,
                               noise_scale=noise_scale, eps=eps, bc=boundary, ic_bc=ic_boundary,
                               derivative_mode=mode, noise_domain_length=noise_domain_lengths,
                               substeps=substeps, dtype=dtype)
        else:
            if noise_law not in (None, "white") or boundary != "P" or ic_boundary not in (None, "P"):
                raise ValueError("The 2D stencil requires white noise and periodic boundaries.")
            scheme = scheme_2d(T, X, Y, noise_truncation=noise_truncation, noise_scale=noise_scale,
                               eps=eps, derivative_mode=mode, noise_domain_lengths=noise_domain_lengths,
                               substeps=substeps, dtype=dtype)
        return cls(graph, scheme, input_scaled=input_scaled, taylor=taylor, product_rule=hopf_cole, eps=eps,
                   dtype=dtype)

    def __init__(self, graph, scheme, *, input_scaled=False, taylor="raise", product_rule=False, eps=1.0,
                 dtype=torch.float64):
        if not isinstance(input_scaled, (bool, np.bool_)):
            raise TypeError("input_scaled must be a boolean.")
        self.dtype = dtype
        scale = scheme.noise_scale
        if scale is None and not input_scaled:
            raise ValueError("A custom scheme needs noise_scale or input_scaled=True.")
        if scale is not None and not np.isfinite(scale):
            raise ValueError("noise_scale must be finite.")
        mode = getattr(graph, "derivative_mode", 0)
        if mode and scheme.derivative_mode is not None and mode != scheme.derivative_mode:
            raise ValueError("Graph and scheme disagree on derivative_mode. Use Features.from_grid.")
        self.scheme, self.noise_scale = scheme, 1.0 if input_scaled else scale
        self.node_trees, self.degrees = graph.to_trees(scheme.dim)
        self.initial_field = getattr(graph, "initial_field", None)
        self._normalize_name = getattr(graph, "normalize_name", str)
        self.names = tuple(graph.output_names)
        self.trees = [self.node_trees[self._normalize_name(name)] for name in self.names]
        self.fields = sorted(set(self.degrees) - {XI, INT})
        self.bphz = BPHZ(scheme, self.degrees, taylor=taylor)
        self._plans = {}
        self.eps, self._gradient_products = eps, {}              # output channel -> tree evaluated by the product rule
        if product_rule:
            if scheme.dim != 1 or scheme.variance is None:
                raise ValueError("The product rule needs a 1D scheme with a declared noise law.")
            self._gradient_products = {i: tree for i, tree in enumerate(self.trees) if gradient_factors(tree)}
        self._external = {name: value for name, value in getattr(graph, "external_values", {}).items()
                          if name in self.fields}

    def _tensor(self, value, device=None):
        if isinstance(value, np.ndarray) and not value.flags.writeable:
            value = value.copy()
        return torch.as_tensor(value, dtype=self.dtype, device=device)

    def _initial_batch(self, U0, batch):
        shape = self.scheme.shape
        if U0 is None:
            return torch.zeros((1,) + shape, dtype=self.dtype)
        if not isinstance(U0, (torch.Tensor, np.ndarray)):
            U0 = np.asarray(U0)
        if tuple(U0.shape) == shape:
            return U0[None]
        if tuple(U0.shape) not in ((1,) + shape, (batch,) + shape):
            raise ValueError(f"Expected a shared initial condition of shape {shape} or one per sample.")
        return U0

    def rates(self, W, diff=True):
        W = self._tensor(W) * self.noise_scale
        if not diff:
            return W
        zero = torch.zeros_like(W[:, :1])
        rates = torch.diff(W, dim=1) / self.scheme.dt
        return torch.cat((rates, zero) if self.scheme.lag else (zero, rates), dim=1)   # zero on the silent slice

    def _plan(self, renormalized, device):
        key = (renormalized, torch.device(device))
        if key not in self._plans:
            self._plans[key] = self.bphz.plan(self.trees, renormalized=renormalized, device=device)
        return self._plans[key]

    def build(self, W, U0=None, *, diff=True, renormalized=True, fields=None):
        """Evaluate one differentiable batch on the input device."""
        rates = self.rates(W, diff)
        grid = (self.scheme.T,) + self.scheme.shape
        if tuple(rates.shape[1:]) != grid:
            raise ValueError(f"Expected noise of shape [batch, {grid}], received {tuple(rates.shape)}.")
        provided = dict(self._external)
        if U0 is not None:
            provided.pop(self.initial_field, None)
        provided.update(fields or {})
        paths = {}
        for name, value in provided.items():
            if name not in self.fields:
                raise ValueError(f"Unknown external field {name!r}.")
            path = self._tensor(value, rates.device)
            if path.ndim <= len(grid):
                path = torch.broadcast_to(path, grid)[None]
            paths[name] = path
        if self.initial_field in self.fields and self.initial_field not in paths:
            u0 = self._tensor(self._initial_batch(U0, len(rates)), rates.device)
            paths[self.initial_field] = self.scheme.initial(u0)
        missing = set(self.fields) - set(paths)
        if missing:
            raise ValueError(f"Missing the paths of the fields {sorted(missing)}.")
        if renormalized:                             # counterterms are conditioned on the fields, if they use them
            shared = {name: path[:1].detach().cpu() for name, path in paths.items() if bool((path == path[:1]).all())}
            if not self.bphz.fields:
                self.bphz.fields = shared
            elif self.bphz.conditioned and any(name not in shared or not torch.equal(shared[name], path)
                                               for name, path in self.bphz.fields.items()):
                raise NotImplementedError("The counterterms were computed for other field paths; build a new "
                                          "Features object for each initial condition.")
        values = self._plan(renormalized, rates.device).evaluate(rates, paths)
        for channel, tree in self._gradient_products.items():
            values[channel] = gradient_product(self, tree, rates, paths, renormalized=renormalized)
        shape = (len(rates), self.scheme.T) + self.scheme.shape     # a channel of shared fields has batch 1
        return torch.stack([value.expand(shape) for value in values], dim=-1)

    def build_batches(self, W, U0=None, *, batch_size=100, device="cpu", output_dtype=None,
                      diff=True, renormalized=True, fields=None):
        """Precompute on device in chunks and store finished batches on CPU."""
        if batch_size < 1 or len(W) < 1:
            raise ValueError("A nonempty sample batch and positive batch_size are required.")
        shape = (len(W), self.scheme.T) + self.scheme.shape + (len(self.names),)
        result = torch.empty(shape, dtype=output_dtype or self.dtype)
        supplied = {**self._external, **(fields or {})}
        if U0 is not None and self.initial_field not in (fields or {}):
            supplied.pop(self.initial_field, None)
            U0 = self._initial_batch(U0, len(W))
        with torch.no_grad():
            for first in range(0, len(W), batch_size):
                part = slice(first, first + batch_size)
                initial = U0 if U0 is None or len(U0) == 1 else U0[part]
                paths = {k: batch_field(v, part, len(W), self.scheme.T, self.scheme.dim)
                         for k, v in supplied.items()}
                result[part] = self.build(self._tensor(W[part], device), initial, diff=diff,
                                          renormalized=renormalized, fields=paths)
        return result

    def build_from_increments(self, increments, U0=None, *, batch, save_every=1, device="cpu",
                              arms=("raw", "renormalized"), output_dtype=None):
        """Stream T-1 increments [B,*shape] on the scheme grid.

        Return ({arm: [B,saved,*shape,C]}, cumulative noise [B,saved,*shape]).
        Cumulative noise retains the input amplitude. Only the integral states
        and selected frames are kept. Initial data propagate with initial_step.
        """
        if self._gradient_products:
            raise NotImplementedError("Streaming evaluates gradient products directly. Use build for the product rule.")
        s, arms = self.scheme, tuple(arms)
        if not arms or set(arms) - {"raw", "renormalized"}:
            raise ValueError("Request raw and/or renormalized features.")
        if batch < 1 or save_every < 1 or (s.T - 1) % save_every:
            raise ValueError("Use a positive batch and a positive save_every dividing the step count.")
        if set(self.fields) - {self.initial_field}:
            raise NotImplementedError("Streaming currently accepts only initial data as an external field.")
        plans = {arm: self._plan(arm == "renormalized", device) for arm in arms}
        if "renormalized" in plans and self.bphz.conditioned:
            raise NotImplementedError("Use build with full field paths for field-dependent counterterms.")
        states = {arm: {} for arm in plans}
        shape = (batch,) + s.shape
        saved = (batch, 1 + (s.T - 1) // save_every) + s.shape
        outputs = {arm: torch.empty(saved + (len(self.names),), device=device, dtype=output_dtype or self.dtype) for arm in plans}
        noise = torch.empty(saved, device=device, dtype=self.dtype)
        zero = torch.zeros(shape, device=device, dtype=self.dtype)
        cumulative, fields = zero, {}
        if self.initial_field in self.fields:
            fields[self.initial_field] = self._tensor(self._initial_batch(U0, batch), device)
        iterator = iter(increments)
        for n in range(s.T):
            delta = zero
            if n != s.silent_slice:
                increment = next(iterator, None)
                if increment is None or tuple(increment.shape) != shape:
                    raise ValueError(f"Expected an increment of shape {shape} at source slot {n}.")
                delta = torch.as_tensor(increment, device=device, dtype=self.dtype)
            if not s.lag:
                cumulative = cumulative + delta
            rates = delta * self.noise_scale / s.dt
            if n % save_every == 0:
                noise[:, n // save_every] = cumulative
            for arm, plan in plans.items():
                values = plan.evaluate(rates, fields, n=n, state=states[arm])
                if n % save_every == 0:
                    for channel, value in enumerate(values):
                        outputs[arm][:, n // save_every, ..., channel] = value
                del values
            if s.lag:
                cumulative = cumulative + delta
            if self.initial_field in fields and n + 1 < s.T:
                fields[self.initial_field] = s.initial_step(fields[self.initial_field])
        if next(iterator, None) is not None:
            raise ValueError(f"Expected exactly {s.T - 1} increments.")
        return outputs, noise

    def index(self, channel):
        """Position of a channel, given as a tree or its name: values[..., features.index(psi**2)]."""
        name = str(channel)
        if name not in self.names:
            raise KeyError(f"{name} is not a channel; the channels are {', '.join(self.names)}.")
        return self.names.index(name)

    def noise_order(self, name):
        return noises(self.node_trees[self._normalize_name(name)])

    @property
    def linear_variance(self):
        """Variance of integrated noise as a time series for stationary schemes."""
        return linear_moments(self.scheme).variance

    @property
    def linear_variance_grid(self):
        """Variance of integrated noise at each point, shaped [T, *space]."""
        s = self.scheme
        if s.variance is None:
            raise ValueError("The variance requires a noise law.")
        if s.stationary:
            variance = self.linear_variance.reshape((s.T,) + (1,) * s.dim)
        else:
            psi = integral(xi(s.dim), (0,) * s.dim)
            correction = self.bphz.counterterm(product(psi, psi))
            variance = -correction if correction is not None else s.variance.new_zeros(())
        return variance.expand((s.T,) + s.shape)

    def contraction_constants(self):
        """Spatially reduced time sums for contractions with at least two lines."""
        self._plan(True, "cpu")
        tables = linear_moments(self.scheme).tables
        return {r: table.sum(1) for r, table in tables.items() if r >= 2}

    def subtracted_expectations(self):
        """{label: [T, *shape]} the expectation subtracted at every divergent tree met so far (minus its
        counterterm); the label is the graph node of the tree if it is one."""
        labels = {tree: name for name, tree in self.node_trees.items()}
        full = (self.scheme.T,) + self.scheme.shape
        return {labels.get(rho, repr(rho)): (-c).expand(full).numpy().copy()
                for rho, c in self.bphz.counterterms.items() if c is not None}


def batch_field(value, part, samples, times, dim):
    """Slice per-sample paths, keeping shared time paths and spatial fields intact."""
    shape = np.shape(value)
    if len(shape) == dim + 2 and shape[:2] == (samples, times):
        return value[part]
    if len(shape) <= dim or shape[:-dim] in ((times,), (1, times)):
        return value
    raise ValueError(f"External field shape {shape} must be spatial, [T,*space], [1,T,*space] or [N,T,*space].")
