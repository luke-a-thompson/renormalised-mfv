"""Exact Gaussian expectations of weighted trees (trees.py).

The value of a weighted tree is its plain (unrenormalized) evaluation, every node multiplied by the counterterms
c[rho] of its weights. Two evaluators of E[value]:

fourier_expectation  for a stationary scheme: Wick's theorem turns the expectation into a sum of diagrams whose
    vertices are the nodes and whose edges are heat kernels and noise covariances. Linear factors at one
    or two vertices use a recurrence. Otherwise each edge is stored by its
    spatial Fourier transform [*K, T, T]; diagrams are reduced by removing vertices with one neighbour (a sum),
    with two neighbours (a matrix product in time for every Fourier mode) and by merging parallel edges (a
    product in space). This covers the series-parallel diagrams; others raise.
mode_expectation     for any scheme: trees that are products of factors with at most one noise each. The
    covariance of two factors at a point is the sum over the noise modes of the product of their responses.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Iterator, Mapping, Sequence

import torch
from torch import Tensor

from .scheme import Scheme
from .trees import INT, XI, Edge, Node, noises


def matchings(items: list) -> Iterator[tuple]:
    """All perfect matchings of a list."""
    if not items:
        yield ()
        return
    for i in range(1, len(items)):
        for rest in matchings(items[1:i] + items[i + 1:]):
            yield ((items[0], items[i]),) + rest


def plain(node: Node) -> bool:
    """No field and no differentiated noise leaf: what the diagrams of fourier_expectation cover."""
    return all((kind == XI and not any(d)) or (kind == INT and plain(child)) for kind, d, child in node.edges)


# ---------------------------------------------------------------------- stationary schemes: diagrams
class LinearMoments:
    """Spatially stationary covariances of X = I[xi], with independent noise slices.

    For one Fourier mode write X_t = A X_{t-1} + B xi_{t-offset}, where offset
    is the lag of the scheme (one for a left source and zero otherwise). Then Cov(X_t, X_s) has symbol
    A**(t-s) V_s for t >= s. Keep V, never a [T,T,*space] field.
    """

    def __init__(self, scheme: Scheme) -> None:
        if not scheme.stationary:
            raise ValueError("Fourier covariances require translation invariance.")
        self.space = tuple(range(-scheme.dim, 0))
        self.offset = scheme.lag
        delta = torch.zeros(scheme.periodic_shape, dtype=torch.float64)
        delta.flatten()[0] = 1.
        impulse = scheme._from_periodic(delta)
        self.A = torch.fft.fftn(scheme._to_periodic(scheme.step(impulse)), dim=self.space)
        response = scheme.advance(torch.zeros_like(impulse), impulse)
        self.B = torch.fft.fftn(scheme._to_periodic(response), dim=self.space)
        self.V = torch.zeros((scheme.T,) + scheme.periodic_shape, dtype=torch.float64)
        decay = self.A.abs().square()
        power = self.B.abs().square() * scheme.spectrum
        for t in range(1, scheme.T):
            self.V[t] = decay * self.V[t - 1] + power * scheme.variance[t - self.offset]
        self.variance = self.V.mean(self.space)
        self.tables: dict[int, Tensor] = {}

    def contraction(self, r: int) -> Tensor:
        """[t,s] = sum_z K(t,s,z) Cov(X_t(z), X_s(0))**r. Reduce space in blocks."""
        if r in self.tables:
            return self.tables[r]
        times = len(self.V)
        table = torch.zeros(times, times, dtype=torch.float64)
        # K contains B, which already includes a propagation for left sources.
        # The covariance still propagates through the entire time lag.
        transfer = self.B
        propagation = self.A if self.offset else torch.ones_like(self.A)
        block = max(1, 2**18 // self.A.numel())
        for lag in range(self.offset, times):
            if r == 0:
                table.diagonal(-lag).fill_(transfer.flatten()[0].real)
            else:
                kernel = torch.fft.ifftn(transfer, dim=self.space).real
                for start in range(0, times - lag, block):
                    stop = min(start + block, times - lag)
                    cov = torch.fft.ifftn(propagation * self.V[start:stop], dim=self.space).real
                    table.diagonal(-lag)[start:stop] = (kernel * cov.pow(r)).sum(self.space)
            transfer = transfer * self.A
            propagation = propagation * self.A
        if not self.offset:
            table[:, 0] = 0.  # right-point sources never use the initial slice
        self.tables[r] = table
        return table


def _local_moment(moments: LinearMoments, node: Node, c: Mapping[tuple, Tensor]) -> Tensor | None:
    """Contract Gaussian factors at one vertex, or two linked by one kernel.

    Recognize the diagram by its edges, independently of spatial dimension, tree
    names, and degrees. More general diagrams use the full Fourier reduction.
    """
    vertices = [node]
    counts = []
    for vertex in vertices:                              # the second vertex is appended by the first
        count = 0
        for kind, d, child in vertex.edges:
            if kind != INT or any(d):
                return None
            if not child.weights and len(child.edges) == 1 and child.edges[0].kind == XI:
                count += 1
            elif len(vertices) == 1:
                vertices.append(child)
            else:
                return None
        counts.append(count)

    weights = []
    for vertex in vertices:
        weight = torch.ones_like(moments.variance)
        for rho in vertex.weights:
            weight = weight * c[rho]
        weights.append(weight)

    # Group Wick pairings by the number r of lines between the vertices.
    a, b = counts[0], counts[1] if len(counts) == 2 else 0
    total = torch.zeros_like(moments.variance)
    if (a + b) % 2:
        return total
    for r in range(a % 2, min(a, b) + 1, 2):
        ways = math.comb(a, r) * math.comb(b, r) * math.factorial(r)
        term = weights[0]
        for i, count in enumerate(counts):
            ways *= math.prod(range(1, count - r, 2))
            pairs = moments.variance.pow((count - r) // 2)
            if i == 0:
                term = term * pairs
            else:
                term = term * (moments.contraction(r) @ (weights[i] * pairs))
        total += ways * term
    return total


def _diagram(scheme: Scheme, node: Node, c: Mapping[tuple, Tensor], weight: list, kernels: list,
             leaves: list) -> int:
    """Append the vertices, kernel edges and noise leaves of a weighted tree; returns the vertex of its root."""
    vertex = len(weight)
    w = torch.ones(scheme.T, dtype=torch.float64)
    for rho in node.weights:
        w = w * c[rho]
    weight.append(w)
    for kind, d, child in node.edges:
        if kind == XI:
            assert not any(d), "differentiated noise: use mode_expectation"
            leaves.append(vertex)
        else:
            kernels.append((vertex, _diagram(scheme, child, c, weight, kernels, leaves), scheme.kernel_hat(d)))
    return vertex


def fourier_expectation(scheme: Scheme, moments: LinearMoments, node: Node, c: Mapping[tuple, Tensor]) -> Tensor:
    """E[value of the weighted tree] as a function of time, [T]; ``moments`` is LinearMoments(scheme) and ``c``
    maps rho to its counterterm [T]."""
    result = _local_moment(moments, node, c)
    if result is not None:
        return result
    weight: list[Tensor] = []
    kernels: list[tuple] = []
    leaves: list[int] = []
    _diagram(scheme, node, c, weight, kernels, leaves)
    if len(leaves) % 2:
        return torch.zeros(scheme.T, dtype=torch.float64)
    covariance = scheme.covariance_hat()
    diagrams = Counter(tuple(sorted(tuple(sorted(pair)) for pair in m)) for m in matchings(leaves))
    total = torch.zeros(scheme.T, dtype=torch.float64)
    for pairs, m in diagrams.items():
        total = total + m * _reduce(scheme, weight, kernels + [(u, v, covariance) for u, v in pairs])
    return total


def _reduce(scheme: Scheme, weight: Sequence[Tensor], edges: Sequence[tuple]) -> Tensor:
    """Sum a diagram over the time and position of every vertex except vertex 0; returns [T]."""
    space, weight = tuple(range(scheme.dim)), list(weight)
    factor: dict[tuple, Tensor] = {}

    def add(u: int, v: int, f: Tensor) -> None:                                   # f [*K, t_u, t_v]
        if u == v:
            weight[u] = weight[u] * f.mean(dim=space).diagonal().real
            return
        if u > v:
            u, v, f = v, u, f.conj().transpose(-1, -2)
        if (u, v) in factor:                            # parallel edges multiply in real space
            f = torch.fft.fftn(torch.fft.ifftn(factor[u, v], dim=space) * torch.fft.ifftn(f, dim=space), dim=space)
        factor[u, v] = f

    def take(u: int, v: int) -> Tensor:
        return factor.pop((u, v)) if u < v else factor.pop((v, u)).conj().transpose(-1, -2)

    for u, v, f in edges:
        add(u, v, f)
    alive = set(range(1, len(weight)))
    while alive:
        neighbours = {v: [a if b == v else b for a, b in factor if v in (a, b)] for v in alive}
        v = min(alive, key=lambda vertex: len(neighbours[vertex]))
        if len(neighbours[v]) == 1:
            (u,) = neighbours[v]
            total = take(u, v)[(0,) * scheme.dim]       # the sum over the position of v is the zero mode
            weight[u] = weight[u] * (total @ weight[v].to(total.dtype)).real
        elif len(neighbours[v]) == 2:
            a, b = neighbours[v]
            add(a, b, (take(a, v) * weight[v]) @ take(v, b))
        else:
            raise NotImplementedError("This counterterm needs a diagram that is not series-parallel.")
        alive.remove(v)
    return weight[0]


# ---------------------------------------------------------------------- any scheme: products of one-noise factors
def evaluate(scheme: Scheme, node: Node, xi: Tensor | None, c: Mapping[tuple, Tensor],
             fields: Mapping[str, Tensor], memo: dict | None = None) -> Any:
    """Plain value of a weighted tree on the noise input xi [B, T, *shape] (None if the tree has no noise)."""
    memo = {} if memo is None else memo
    value: Any = 1.0
    for rho in node.weights:
        value = value * c[rho]
    for edge in node.edges:
        if edge not in memo:
            kind, d, child = edge
            source: Any
            if kind == XI:
                source = xi
            elif kind == INT:
                inner = evaluate(scheme, child, xi, c, fields, memo)
                if not torch.is_tensor(inner) or inner.dim() < 2 + scheme.dim:
                    inner = inner * torch.ones((1, scheme.T) + scheme.shape, dtype=torch.float64)
                source = scheme.integrate(inner)
            else:
                source = fields[kind]
            memo[edge] = scheme.derive(source, d)
        value = value * memo[edge]
    return value


def _shift_invariant(edge: Edge) -> bool:
    """A kernel chain down to one noise, with no multiplier on the way: its response to a later time slice is the
    shifted response to an earlier one."""
    kind, _, child = edge
    return kind == XI or (kind == INT and not child.weights and len(child.edges) == 1
                          and _shift_invariant(child.edges[0]))


def mode_expectation(scheme: Scheme, node: Node, c: Mapping[tuple, Tensor], fields: Mapping[str, Tensor]) -> Any:
    """E[value of the weighted tree] on the grid, [T, *shape] (or broadcastable to it)."""
    value: Any = 1.0
    linear: list[Edge] = []
    for rho in node.weights:
        value = value * c[rho]
    for edge in node.edges:
        count = noises((edge,))
        if count == 0:
            value = value * evaluate(scheme, Node(edges=(edge,)), None, c, fields)[0]
        elif count == 1:
            linear.append(edge)
        else:
            raise NotImplementedError("A counterterm with a nonlinear factor needs a stationary scheme "
                                      "(translation-invariant noise law and operators, no field inside).")
    if len(linear) % 2:
        return 0.0 * value
    if not linear:
        return value
    slices = [n for n in range(scheme.T) if scheme.variance[n] > 0]
    if not slices:
        return 0.0 * value
    distinct = sorted(set(linear))
    pairs = sorted({tuple(sorted(pair)) for m in matchings(linear) for pair in m})
    fast = all(_shift_invariant(edge) for edge in distinct)
    # Right-point integrals ignore slice 0, while bare noise leaves can use it.
    # A response at 0 therefore cannot stand in for the later impulses.
    if not scheme.lag and slices[0] == 0:
        fast = False
    cov: dict[tuple, Any] = {pair: 0.0 for pair in pairs}
    for e in scheme.mode_chunks(slices[:1] if fast else slices):
        response = {edge: evaluate(scheme, Node(edges=(edge,)), e, c, fields) for edge in distinct}
        for a, b in pairs:
            cov[a, b] = cov[a, b] + (response[a] * response[b]).sum(dim=0)
    if fast:                                            # the other time slices are shifts of the first one
        for pair, first in cov.items():
            total = torch.zeros_like(first)
            for n in slices:
                shift = n - slices[0]
                total[shift:] += scheme.variance[n] / scheme.variance[slices[0]] * first[:scheme.T - shift]
            cov[pair] = total
    moment: Any = 0.0
    for m in matchings(linear):
        term: Any = 1.0
        for pair in m:
            term = term * cov[tuple(sorted(pair))]
        moment = moment + term
    return value * moment
