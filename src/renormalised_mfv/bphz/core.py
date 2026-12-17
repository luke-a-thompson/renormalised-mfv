"""BPHZ renormalization of model feature vectors by the recursion on trees.

For a tree tau = tau_1 ... tau_m (a product of edges) write ring(tau) = prod_i hat(tau_i), where hat of a noise
is the noise, hat of a field is the field, and hat(D^d I[sigma]) = D^d I[hat(sigma)]. Then

    hat(tau) = ring(tau) + sum over cuts (rho, theta) of tau with rho divergent   c_rho * ring(theta),
    c_rho    = - E[ ring(rho) + sum over cuts (rho', theta) of rho, rho' divergent, rho' != rho  c_rho' * ring(theta) ],

so that E[hat(rho)] = 0 for every divergent rho. A tree is divergent if it has at least two edges at the root, at
least one noise and negative degree. Expectations are exact Gaussian moments on the scheme (moments.py), with the
fields held fixed.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
from torch import Tensor

from .moments import LinearMoments, fourier_expectation, mode_expectation, plain
from .scheme import Scheme
from .trees import INT, XI, Edge, Node, cuts, degree, field_names, name, noises


def _weights(node: Node) -> set:
    """The trees whose counterterms multiply some node of a weighted tree."""
    return set(node.weights).union(*(_weights(edge.child) for edge in node.edges if edge.kind == INT))


class BPHZ:
    """``degrees`` maps XI, INT and each field name to its degree. ``fields`` maps field names to the fixed paths
    [1, T, *shape] that the expectations are conditioned on; they are needed only if a counterterm involves a
    field. ``taylor='raise'`` refuses a counterterm that BPHZ would accompany with polynomial (derivative)
    counterterms, which are not implemented; 'ignore' drops those and keeps the leading one.
    """

    def __init__(self, scheme: Scheme, degrees: Mapping, *, fields: Mapping[str, Tensor] | None = None,
                 taylor: str = "raise") -> None:
        if taylor not in ("raise", "ignore"):
            raise ValueError("taylor must be 'raise' or 'ignore'.")
        self.scheme, self.degrees, self.fields, self.taylor = scheme, dict(degrees), dict(fields or {}), taylor
        self.counterterms: dict[tuple, Any] = {}     # rho -> tensor [T, 1.. or *shape], or None if it vanishes
        self.conditioned = False                     # whether some counterterm used the fields
        self._linear_moments: LinearMoments | None = None

    @property
    def linear_moments(self) -> LinearMoments:
        """The covariances of I[xi] on a stationary scheme (moments.LinearMoments)."""
        if self._linear_moments is None:
            self._linear_moments = LinearMoments(self.scheme)
        return self._linear_moments

    def linear_variance(self) -> Tensor:
        """Var(I[xi]), broadcastable to [T, *shape]."""
        scheme = self.scheme
        if scheme.stationary:
            return self.linear_moments.variance.reshape((scheme.T,) + (1,) * scheme.dim)
        psi = Edge(INT, (), (Edge(XI),))
        counterterm = self.counterterm((psi, psi))
        return torch.zeros((), dtype=torch.float64) if counterterm is None else -counterterm

    def divergent(self, tree: tuple) -> bool:
        return len(tree) >= 2 and noises(tree) >= 1 and degree(tree, self.degrees) < 0

    def _subtractions(self, tree: tuple, skip_full: bool = False) -> Iterator[tuple[tuple, tuple, int]]:
        """(rho, theta, multiplicity) for the cuts of ``tree`` that carry a nonzero counterterm."""
        for (rho, theta, inner), m in cuts(tree).items():
            if not self.divergent(rho) or (skip_full and rho == tree) or self.counterterm(rho) is None:
                continue
            if inner and self.taylor == "raise" and degree(rho, self.degrees) < -1:
                raise NotImplementedError(
                    f"The divergent tree {name(rho)} has degree {degree(rho, self.degrees)} < -1 and is cut out below "
                    "its root: BPHZ adds derivative counterterms there, which are not implemented.")
            yield rho, theta, m

    # ------------------------------------------------------------------ counterterms
    def counterterm(self, rho: tuple) -> Tensor | None:
        if rho not in self.counterterms:
            if noises(rho) % 2:                      # an odd polynomial of a centred Gaussian
                self.counterterms[rho] = None
            else:
                # Fields at the root are deterministic factors of the expectation: group the terms by them, so
                # that groups cancelling to rounding (e.g. chaoses of different order, or a field times a tree
                # that is already centred) give no counterterm and need no field values.
                groups: dict[tuple, tuple] = {}
                for node, coefficient in self._expand(rho, skip_full=True).items():
                    outer = tuple(edge for edge in node.edges if edge.is_field)
                    inner = Node(node.weights, tuple(edge for edge in node.edges if not edge.is_field))
                    term = coefficient * self._expectation(inner)
                    total, scale = groups.get(outer, (0.0, 0.0))
                    groups[outer] = (total + term, scale + float(term.abs().max()))
                result = None
                for outer, (total, scale) in groups.items():
                    if float(total.abs().max()) > 1e-12 * scale:
                        for kind, d, _ in outer:
                            total = total * self.scheme.derive(self._field(kind), d)[0]
                        result = -total if result is None else result - total
                self.counterterms[rho] = result
        return self.counterterms[rho]

    def _field(self, kind: str) -> Tensor:
        if kind not in self.fields:
            raise NotImplementedError(
                f"A counterterm depends on the field {kind}: the expectations are conditioned on its fixed path. "
                f"Give it to BPHZ as fields={{{kind!r}: ...}}, or use Features.condition_on.")
        self.conditioned = True
        return self.fields[kind]

    def _expectation(self, node: Node) -> Tensor:
        scheme = self.scheme
        c = {rho: self.counterterms[rho] for rho in _weights(node)}
        if scheme.stationary and plain(node) and all(v.numel() == scheme.T for v in c.values()):
            c = {rho: value.reshape(scheme.T) for rho, value in c.items()}
            moment = fourier_expectation(scheme, self.linear_moments, node, c)
            return moment.reshape((scheme.T,) + (1,) * scheme.dim)
        fields = {kind: self._field(kind) for kind in field_names(node)}
        return torch.as_tensor(mode_expectation(scheme, node, c, fields), dtype=torch.float64)

    def _expand(self, tree: tuple, skip_full: bool = False) -> dict[Node, int]:
        """hat(tree) as {weighted tree: coefficient} (see moments.py), every counterterm written out."""
        terms = dict(self._expand_ring(tree))
        for rho, theta, m in self._subtractions(tree, skip_full):
            for ring, coefficient in self._expand_ring(theta).items():
                node = Node(tuple(sorted(ring.weights + (rho,))), ring.edges)
                terms[node] = terms.get(node, 0) + m * coefficient
        return terms

    def _expand_ring(self, tree: tuple) -> dict[Node, int]:
        terms = {Node(): 1}
        for kind, d, child in tree:
            if kind == INT:
                factor = {Node(edges=(Edge(INT, d, node),)): k for node, k in self._expand(child).items()}
            else:
                factor = {Node(edges=(Edge(kind, d, Node()),)): 1}
            product: dict[Node, int] = {}
            for a, k1 in terms.items():
                for b, k2 in factor.items():
                    node = Node(tuple(sorted(a.weights + b.weights)), tuple(sorted(a.edges + b.edges)))
                    product[node] = product.get(node, 0) + k1 * k2
            terms = product
        return terms

    # ------------------------------------------------------------------ features
    def plan(self, trees: Sequence[tuple], *, renormalized: bool = True,
             device: torch.device | str = "cpu") -> EvaluationPlan:
        """Compile the products and cuts once, for either full paths or successive frames."""
        if renormalized and self.scheme.variance is None:
            raise ValueError("Renormalization requires a scheme with a noise law.")
        return EvaluationPlan(self, tuple(trees), renormalized, device)

    def evaluate(self, trees: Sequence[tuple], xi: Tensor, fields: Mapping[str, Tensor] | None = None, *,
                 renormalized: bool = True) -> list[Tensor]:
        """Evaluate all outputs on rates xi [B,T,*shape]."""
        return self.plan(trees, renormalized=renormalized, device=xi.device).evaluate(xi, fields or {})


class EvaluationPlan:
    """Products in dependency order. A cut adds its coefficient times a product.

    An integration is shared by all consumers of its input tree, including different derivatives.
    ``evaluate`` takes whole paths. ``evaluate_frame`` takes one time slice after another and keeps, per stream,
    the undifferentiated integrals as its state: lagged (left) sources advance after the frame, right sources on
    first use.
    """

    def __init__(self, bphz: BPHZ, outputs: tuple, renormalized: bool, device: torch.device | str) -> None:
        self.scheme, self.outputs = bphz.scheme, outputs
        self.terms: dict[tuple, list] = {}           # tree -> [(coefficient or None, ((edge, power), ...)), ...]
        for tree in outputs:
            self._add(bphz, tree, renormalized, device)

    def _add(self, bphz: BPHZ, tree: tuple, renormalized: bool, device: torch.device | str) -> None:
        if tree in self.terms:
            return
        terms: list[tuple] = [(None, tree)]
        if renormalized:
            terms += [((m * bphz.counterterms[rho]).to(device), theta) for rho, theta, m in bphz._subtractions(tree)]
        for _, factors in terms:
            for kind, _, child in factors:
                if kind == INT:
                    self._add(bphz, child, renormalized, device)
        self.terms[tree] = [(coefficient, tuple(Counter(factors).items())) for coefficient, factors in terms]

    def evaluate(self, xi: Tensor, fields: Mapping[str, Tensor]) -> list[Tensor]:
        """The outputs on rates xi [B, T, *shape] and field paths [B or 1, T, *shape]."""
        hats, _ = self._hats(xi, fields, lambda child, source: self.scheme.integrate(source))
        return [hats[tree] for tree in self.outputs]

    def evaluate_frame(self, n: int, xi: Tensor, fields: Mapping[str, Tensor], state: dict) -> list[Tensor]:
        """The outputs at time slice n, on rates and fields [B, *shape]; ``state`` is a dict kept by the caller,
        empty before slice 0."""
        scheme = self.scheme

        def integral(child: tuple, source: Tensor) -> Tensor:
            if child not in state:
                return torch.zeros_like(source)
            return state[child] if scheme.lag else scheme.advance(state[child], source)

        hats, integrals = self._hats(xi, fields, integral, n)
        if n + 1 < scheme.T:
            for child, current in integrals.items():
                state[child] = scheme.advance(current, hats[child]) if scheme.lag else current
        return [hats[tree] for tree in self.outputs]

    def _hats(self, xi: Tensor, fields: Mapping[str, Tensor], integral: Callable[[tuple, Tensor], Tensor],
              n: int | None = None) -> tuple[dict[tuple, Tensor], dict[tuple, Tensor]]:
        """({tree: value}, {tree: its integral}); ``integral(tree, value)`` integrates, coefficients are read at
        slice ``n`` if given."""
        hats: dict[tuple, Tensor] = {}
        integrals: dict[tuple, Tensor] = {}
        edges: dict[tuple, Tensor] = {}
        for tree, terms in self.terms.items():
            value: Any = None
            for coefficient, factors in terms:
                term: Any = None
                for edge, power in factors:
                    if edge not in edges:
                        kind, d, child = edge
                        if kind != INT:
                            source = xi if kind == XI else fields[kind]
                        else:
                            if child not in integrals:
                                integrals[child] = integral(child, hats[child])
                            source = integrals[child]
                        edges[edge] = self.scheme.derive(source, d)
                    factor = edges[edge] if power == 1 else edges[edge].pow(power)
                    term = factor if term is None else term * factor
                if term is None:                     # the empty product
                    term = torch.ones_like(xi[:1])
                if coefficient is not None:
                    term = (coefficient if n is None else coefficient[n]) * term
                value = term if value is None else value + term
            hats[tree] = value
        return hats, integrals
