"""Decorated trees as nested tuples, their names, degrees and cuts.

A tree is a sorted tuple of edges leaving its root, so a tree is the product of its edges and () is the unit.
An edge is Edge(kind, d, child): kind is XI (a noise leaf), INT (the kernel, child = the integrated tree) or the
name of a deterministic field (a leaf); d is the spatial derivative multi-index applied to the edge, written
without trailing zeros. An Edge is a tuple, so a tree written out as plain (kind, d, child) tuples is the same tree.

A weighted tree is Node(weights, edges): ``weights`` is a tuple of trees rho whose counterterms multiply the node,
and the child of each of its edges is again a weighted tree. The renormalized value of a tree is a sum of weighted
trees (core.py), whose expectations moments.py computes.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from typing import Any, Iterator, Mapping, NamedTuple, Sequence, Union

XI, INT = "xi", "I"
_AXES = "xyz"


class Edge(NamedTuple):
    kind: str
    d: tuple = ()
    child: Any = ()                              # a tree; inside a weighted tree, a weighted tree

    @property
    def is_field(self) -> bool:
        return self.kind not in (XI, INT)


class Node(NamedTuple):
    weights: tuple = ()
    edges: tuple = ()


def _orders(d: Sequence[int]) -> tuple:
    d = tuple(d)
    while d and not d[-1]:
        d = d[:-1]
    return d


def xi() -> tuple:
    return (Edge(XI),)


def field(name: str, d: Sequence[int] = ()) -> tuple:
    return (Edge(name, _orders(d)),)


def integral(tree: tuple, d: Sequence[int] = ()) -> tuple:
    return (Edge(INT, _orders(d), tree),)


def product(*trees: tuple) -> tuple:
    return tuple(sorted(edge for tree in trees for edge in tree))


def walk(tree: Union[tuple, Node]) -> Iterator[Edge]:
    """Every edge of a tree or of a weighted tree, from the root down."""
    for edge in getattr(tree, "edges", tree):
        edge = Edge(*edge)
        yield edge
        if edge.kind == INT:
            yield from walk(edge.child)


def noises(tree: Union[tuple, Node]) -> int:
    return sum(edge.kind == XI for edge in walk(tree))


def field_names(tree: Union[tuple, Node]) -> set:
    return {edge.kind for edge in walk(tree) if edge.is_field}


def has_derivative(tree: Union[tuple, Node]) -> bool:
    return any(any(edge.d) for edge in walk(tree))


def name(tree: tuple) -> str:
    """'xi * I[xi]^2 * Dx u0': the noise first, then the factors in alphabetical order, equal ones as a power."""
    factors = Counter(_edge_name(Edge(*edge)) for edge in tree)
    return " * ".join(factor if power == 1 else f"({factor})^{power}" if " " in factor else f"{factor}^{power}"
                      for factor, power in sorted(factors.items(), key=lambda item: (item[0] != XI, item[0]))) or "1"


def _edge_name(edge: Edge) -> str:
    prefix = "".join(f"D{_AXES[axis] if axis < len(_AXES) else axis}" + ("" if order == 1 else f"^{order}") + " "
                     for axis, order in enumerate(edge.d) if order)
    return prefix + (f"I[{name(edge.child)}]" if edge.kind == INT else edge.kind)


def degree(tree: tuple, degrees: Mapping) -> Fraction:
    """Sum of the edge degrees; ``degrees`` maps XI, INT and every field name to its degree."""
    return sum((Fraction(degrees[kind]) - sum(d) + (degree(child, degrees) if kind == INT else 0)
                for kind, d, child in tree), Fraction(0))


@lru_cache(maxsize=None)
def cuts(tree: tuple) -> Counter:
    """{(kept, cut, inner): multiplicity} over all cuts of ``tree``.

    A cut keeps some edges of the root and, recursively, some edges of the child of every kept kernel edge.
    ``kept`` is the kept tree (it contains the root), ``cut`` is the product of the edges cut off, and ``inner``
    says whether an edge was cut off below the root. The result must not be modified.
    """
    result: Counter = Counter({((), (), False): 1})
    for edge in tree:
        kind, d, child = edge
        options: Counter = Counter({((), (edge,), False): 1})                      # cut the edge off
        if kind == INT:                                                    # or keep it with a cut of its child
            for (kept, cut, inner), m in cuts(child).items():
                options[((Edge(INT, d, kept),), cut, inner or bool(cut))] += m
        else:
            options[((edge,), (), False)] += 1
        new: Counter = Counter()
        for (kept, cut, inner), m in result.items():
            for (edge_kept, edge_cut, edge_inner), k in options.items():
                new[(kept + edge_kept, cut + edge_cut, inner or edge_inner)] += m * k
        result = new
    ordered: Counter = Counter()
    for (kept, cut, inner), m in result.items():
        ordered[(tuple(sorted(kept)), tuple(sorted(cut)), inner)] += m
    return ordered
