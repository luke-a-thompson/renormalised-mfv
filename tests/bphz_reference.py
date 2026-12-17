"""Brute-force BPHZ on a tiny grid, written from the definitions and sharing no code with renormalised_mfv.bphz.

The noise is xi = sum_i z_i e_i with z standard normal and e_i one basis function on one time slice. Every tree
is then a polynomial in z with coefficients on the grid, stored densely: {degree p: tensor [m] * p + [T, *shape]}.
Expectations are sums over all pairings of the z-indices. The cuts of a tree are found by trying every subset of
its edges. The recursion is

    hat(tau) = ring(tau) + sum over cuts (rho, theta), rho divergent   c_rho ring(theta),
    c_rho    = -E[hat(rho) without the term of the cut rho = everything],

with ring(tau) the product over the root edges of hat(edge) and hat(D^d I[sigma]) = D^d I[hat(sigma)].
Only the tree format is shared with the package: a tree is a sorted tuple of edges (kind, d, child).
"""
from fractions import Fraction

import torch

XI, INT = "xi", "I"


def pairings(items):
    if not items:
        yield []
        return
    first = items[0]
    for k in range(1, len(items)):
        for rest in pairings(items[1:k] + items[k + 1:]):
            yield [(first, items[k])] + rest


def edge_paths(tree, prefix=()):
    for index, (_, _, child) in enumerate(tree):
        yield prefix + (index,)
        yield from edge_paths(child, prefix + (index,))


def edge_at(tree, path):
    edge = tree[path[0]]
    for index in path[1:]:
        edge = edge[2][index]
    return edge


def all_cuts(tree):
    """Every (kept tree, cut edges, cut below the root?) with repetition: one entry per set of kept edges that
    contains, with an edge, the edge above it."""
    paths = list(edge_paths(tree))

    def keep(subtree, prefix, chosen):
        return tuple(sorted((kind, d, keep(child, prefix + (index,), chosen))
                            for index, (kind, d, child) in enumerate(subtree) if prefix + (index,) in chosen))

    for mask in range(2 ** len(paths)):
        chosen = {path for bit, path in enumerate(paths) if mask >> bit & 1}
        if any(len(path) > 1 and path[:-1] not in chosen for path in chosen):
            continue
        cut = [path for path in paths if path not in chosen and (len(path) == 1 or path[:-1] in chosen)]
        yield keep(tree, (), chosen), [edge_at(tree, path) for path in cut], any(len(path) > 1 for path in cut)


def count_noises(tree):
    return sum(1 if kind == XI else count_noises(child) for kind, _, child in tree)


class Reference:
    """``spec`` holds the keyword arguments of renormalised_mfv.bphz.Scheme (times, dt, shape, step, source, variance,
    derivative, basis); ``fields`` maps names to paths [T, *shape]."""

    def __init__(self, spec, degrees, fields=None):
        self.T, self.dt, self.shape = spec["times"], spec["dt"], tuple(spec["shape"])
        self.step, self.source, self.derivative = spec["step"], spec["source"], spec.get("derivative")
        self.degrees, self.fields = degrees, fields or {}
        self.grid = (self.T,) + self.shape
        variance = torch.as_tensor(spec["variance"], dtype=torch.float64)
        modes = None
        for basis in spec["basis"]:
            basis = torch.as_tensor(basis, dtype=torch.float64)
            modes = basis if modes is None else \
                torch.einsum("m...,nz->mn...z", modes, basis).reshape(-1, *modes.shape[1:], basis.shape[1])
        slices = [n for n in range(self.T) if variance[n] > 0]
        self.noise = torch.zeros((len(slices), len(modes)) + self.grid, dtype=torch.float64)
        for row, n in enumerate(slices):
            self.noise[row, :, n] = variance[n].sqrt() * modes
        self.noise = self.noise.reshape((-1,) + self.grid)             # [m, T, *shape]: xi = sum_i z_i noise[i]
        self.m = len(self.noise)
        self._edges, self._hats, self._counterterms = {}, {}, {}

    # ------------------------------------------------------------------ the operations of the scheme
    def integrate(self, f):
        g = f.movedim(-len(self.grid), 0)
        out = torch.zeros_like(g)
        for n in range(1, self.T):
            if self.source == "right_in":
                out[n] = self.step(out[n - 1] + self.dt * g[n])
            elif self.source == "right_out":
                out[n] = self.step(out[n - 1]) + self.dt * g[n]
            else:
                out[n] = self.step(out[n - 1] + self.dt * g[n - 1])
        return out.movedim(0, -len(self.grid))

    def derive(self, f, d):
        for axis, order in enumerate(d):
            for _ in range(order):
                f = self.derivative(f, axis)
        return f

    # ------------------------------------------------------------------ polynomials in z
    def constant(self, value=1.0):
        return {0: value * torch.ones(self.grid, dtype=torch.float64)}

    def linear(self, poly, operation):
        return {p: operation(coefficient) for p, coefficient in poly.items()}

    def add(self, a, b):
        return {p: a.get(p, 0) + b.get(p, 0) for p in set(a) | set(b)}

    def multiply(self, a, b):
        out = {}
        for p, x in a.items():
            for q, y in b.items():
                out[p + q] = out.get(p + q, 0) + x.reshape(x.shape[:p] + (1,) * q + x.shape[p:]) * y
        return out

    def expectation(self, poly):
        """E over z standard normal, [T, *shape]."""
        total = torch.zeros(self.grid, dtype=torch.float64)
        for p, coefficient in poly.items():
            if p % 2:
                continue
            for pairing in pairings(list(range(p))):
                letters = [None] * p
                for label, (i, j) in enumerate(pairing):
                    letters[i] = letters[j] = "abcdefgh"[label]
                total = total + torch.einsum("".join(letters) + "...->...", coefficient)
        return total

    def value(self, poly, z):
        """The polynomial at one point z [m], [T, *shape]."""
        total = torch.zeros(self.grid, dtype=torch.float64)
        for p, coefficient in poly.items():
            for _ in range(p):
                coefficient = torch.tensordot(z, coefficient, dims=([0], [0]))
            total = total + coefficient
        return total

    def xi(self, z):
        return torch.tensordot(z, self.noise, dims=([0], [0]))

    # ------------------------------------------------------------------ trees
    def degree(self, tree):
        return sum((Fraction(self.degrees[kind]) - sum(d) + (self.degree(child) if kind == INT else 0)
                    for kind, d, child in tree), Fraction(0))

    def divergent(self, tree):
        return len(tree) >= 2 and count_noises(tree) >= 1 and self.degree(tree) < 0

    def edge(self, edge, renormalized=True):
        key = (edge, renormalized)
        if key not in self._edges:
            kind, d, child = edge
            if kind == XI:
                poly = {1: self.noise}
            elif kind == INT:
                poly = self.linear(self.hat(child) if renormalized else self.raw(child), self.integrate)
            else:
                poly = {0: torch.as_tensor(self.fields[kind], dtype=torch.float64).expand(self.grid)}
            self._edges[key] = self.linear(poly, lambda f: self.derive(f, d))
        return self._edges[key]

    def raw(self, tree):
        poly = self.constant()
        for edge in tree:
            poly = self.multiply(poly, self.edge(edge, renormalized=False))
        return poly

    def ring(self, edges):
        poly = self.constant()
        for edge in edges:
            poly = self.multiply(poly, self.edge(edge))
        return poly

    def hat(self, tree, without_full_cut=False):
        key = (tree, without_full_cut)
        if key not in self._hats:
            poly = self.ring(tree)
            for kept, cut, _ in all_cuts(tree):
                if not self.divergent(kept) or (without_full_cut and kept == tree):
                    continue
                term = self.ring(cut)
                poly = self.add(poly, {p: self.counterterm(kept) * coefficient for p, coefficient in term.items()})
            self._hats[key] = poly
        return self._hats[key]

    def counterterm(self, tree):
        if tree not in self._counterterms:
            self._counterterms[tree] = -self.expectation(self.hat(tree, without_full_cut=True))
        return self._counterterms[tree]
