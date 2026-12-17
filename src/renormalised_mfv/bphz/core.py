"""BPHZ renormalization of model feature vectors by the recursion on trees.

For a tree tau = tau_1 ... tau_m (a product of edges) write ring(tau) = prod_i hat(tau_i), where hat of a noise
is the noise, hat of a field is the field, and hat(D^d I[sigma]) = D^d I[hat(sigma)]. Then

    hat(tau) = ring(tau) + sum over cuts (rho, theta) of tau with rho divergent   c_rho * ring(theta),
    c_rho    = - E[ ring(rho) + sum over cuts (rho', theta) of rho, rho' divergent, rho' != rho   c_rho' * ring(theta) ],

so that E[hat(rho)] = 0 for every divergent rho. A tree is divergent if it has at least two edges at the root, at
least one noise and negative degree. Expectations are exact Gaussian moments on the scheme (moments.py), with the
fields held fixed.
"""
from __future__ import annotations

from collections import Counter

import torch

from .moments import Node, fourier_expectation, mode_expectation, plain
from .trees import INT, XI, Edge, cuts, degree, noises


def _field_names(node):
    return {edge.kind for edge in node.edges if edge.is_field}.union(
        *(_field_names(edge.child) for edge in node.edges if edge.kind == INT))


def _weights(node):
    """The trees whose counterterms multiply some node of a weighted tree."""
    return set(node.weights).union(*(_weights(edge.child) for edge in node.edges if edge.kind == INT))


class BPHZ:
    """``degrees`` maps XI, INT and each field name to its degree. ``fields`` maps field names to the fixed paths
    [1, T, *shape] that the expectations are conditioned on; they are needed only if a counterterm involves a
    field. ``taylor='raise'`` refuses a counterterm that BPHZ would accompany with polynomial (derivative)
    counterterms, which are not implemented; 'ignore' drops those and keeps the leading one.
    """

    def __init__(self, scheme, degrees, *, fields=None, taylor="raise"):
        if taylor not in ("raise", "ignore"):
            raise ValueError("taylor must be 'raise' or 'ignore'.")
        self.scheme, self.degrees, self.fields, self.taylor = scheme, dict(degrees), dict(fields or {}), taylor
        self.counterterms = {}                       # rho -> tensor [T, 1.. or *shape], or None if it vanishes
        self.conditioned = False                     # whether some counterterm used the fields

    def divergent(self, tree):
        return len(tree) >= 2 and noises(tree) >= 1 and degree(tree, self.degrees) < 0

    def _subtractions(self, tree, skip_full=False):
        """(rho, theta, multiplicity) for the cuts of ``tree`` that carry a nonzero counterterm."""
        for (rho, theta, inner), m in cuts(tree).items():
            if not self.divergent(rho) or (skip_full and rho == tree) or self.counterterm(rho) is None:
                continue
            if inner and self.taylor == "raise" and degree(rho, self.degrees) < -1:
                raise NotImplementedError(
                    f"The divergent tree {rho} has degree {degree(rho, self.degrees)} < -1 and is cut out below "
                    "its root: BPHZ adds derivative counterterms there, which are not implemented.")
            yield rho, theta, m

    # ------------------------------------------------------------------ counterterms
    def counterterm(self, rho):
        if rho not in self.counterterms:
            if noises(rho) % 2:                      # an odd polynomial of a centred Gaussian
                self.counterterms[rho] = None
            else:
                # Fields at the root are deterministic factors of the expectation: group the terms by them, so
                # that groups cancelling to rounding (e.g. chaoses of different order, or a field times a tree
                # that is already centred) give no counterterm and need no field values.
                groups = {}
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

    def _field(self, name):
        if name not in self.fields:
            raise NotImplementedError(
                f"A counterterm depends on the field {name}: give BPHZ the fixed path fields={{{name!r}: ...}} "
                "that the expectations are conditioned on.")
        self.conditioned = True
        return self.fields[name]

    def _expectation(self, node):
        scheme = self.scheme
        c = {rho: self.counterterms[rho] for rho in _weights(node)}
        if scheme.stationary and plain(node) and all(v.numel() == scheme.T for v in c.values()):
            c = {rho: value.reshape(scheme.T) for rho, value in c.items()}
            return fourier_expectation(scheme, node, c).reshape((scheme.T,) + (1,) * scheme.dim)
        fields = {name: self._field(name) for name in _field_names(node)}
        return torch.as_tensor(mode_expectation(scheme, node, c, fields), dtype=torch.float64)

    def _expand(self, tree, skip_full=False):
        """hat(tree) as {weighted tree: coefficient} (see moments.py), every counterterm written out."""
        terms = dict(self._expand_ring(tree))
        for rho, theta, m in self._subtractions(tree, skip_full):
            for ring, coefficient in self._expand_ring(theta).items():
                node = Node(tuple(sorted(ring.weights + (rho,))), ring.edges)
                terms[node] = terms.get(node, 0) + m * coefficient
        return terms

    def _expand_ring(self, tree):
        terms = {Node(): 1}
        for kind, d, child in tree:
            if kind == INT:
                factor = {Node(edges=(Edge(INT, d, node),)): k for node, k in self._expand(child).items()}
            else:
                factor = {Node(edges=(Edge(kind, d, Node()),)): 1}
            product = {}
            for a, k1 in terms.items():
                for b, k2 in factor.items():
                    node = Node(tuple(sorted(a.weights + b.weights)), tuple(sorted(a.edges + b.edges)))
                    product[node] = product.get(node, 0) + k1 * k2
            terms = product
        return terms

    # ------------------------------------------------------------------ features
    def plan(self, trees, *, renormalized=True, device="cpu"):
        """Compile the products and cuts once, for either full paths or successive frames."""
        if renormalized and self.scheme.variance is None:
            raise ValueError("Renormalization requires a scheme with a noise law.")
        return EvaluationPlan(self, tuple(trees), renormalized, device)

    def evaluate(self, trees, xi, fields=None, *, renormalized=True):
        """Evaluate all outputs on rates xi [B,T,*shape]."""
        plan = self.plan(trees, renormalized=renormalized, device=xi.device)
        return plan.evaluate(xi, fields or {})


class EvaluationPlan:
    """Products in dependency order. A cut adds its coefficient times a product.

    An integration is shared by all consumers of its input tree, including
    different derivatives. In streaming mode its state is the undifferentiated
    integral. Lagged (left) sources advance after the frame, right sources on first use.
    """

    def __init__(self, bphz, outputs, renormalized, device):
        self.scheme, self.outputs = bphz.scheme, outputs
        self.terms = {}

        def visit(tree):
            if tree in self.terms:
                return
            terms = []
            if renormalized:
                for rho, theta, m in bphz._subtractions(tree):
                    terms.append(((m * bphz.counterterms[rho]).to(device), theta))
            for edges in (tree, *(factors for _, factors in terms)):
                for kind, _, child in edges:
                    if kind == INT:
                        visit(child)
            self.terms[tree] = [(None, tuple(Counter(tree).items()))] + [
                (c, tuple(Counter(factors).items())) for c, factors in terms]

        try:
            for tree in outputs:
                visit(tree)
        finally:
            visit = None  # Break the recursive closure's reference to this plan.

    def evaluate(self, xi, fields, *, n=None, state=None):
        """Evaluate a whole path, or frame n with a mutable per-stream state."""
        scheme = self.scheme
        one = torch.ones_like(xi[:1])
        hats, integrals, edges = {}, {}, {}

        def integral(child):
            if n is None:
                return scheme.integrate(hats[child])
            if child not in state:
                return torch.zeros_like(hats[child])
            if scheme.lag:
                return state[child]
            return scheme.advance(state[child], hats[child])

        def edge_value(edge):
            if edge not in edges:
                kind, d, child = edge
                if kind == INT:
                    if child not in integrals:
                        integrals[child] = integral(child)
                    source = integrals[child]
                else:
                    source = xi if kind == XI else fields[kind]
                edges[edge] = scheme.derive(source, d)
            return edges[edge]

        for tree, terms in self.terms.items():
            value = None
            for coefficient, factors in terms:
                product = None
                for edge, power in factors:
                    factor = edge_value(edge)
                    if power != 1:
                        factor = factor.pow(power)
                    product = factor if product is None else product * factor
                if product is None:
                    product = one
                if coefficient is None:
                    value = product
                else:
                    value = value + (coefficient if n is None else coefficient[n]) * product
            hats[tree] = value
        if n is not None and n + 1 < scheme.T:
            for child, current in integrals.items():
                state[child] = scheme.advance(current, hats[child]) if scheme.lag else current
        return [hats[tree] for tree in self.outputs]
