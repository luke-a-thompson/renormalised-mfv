"""Decorated trees as nested tuples, their degrees and their cuts.

A tree is a sorted tuple of edges leaving its root, so a tree is the product of its edges and () is the unit.
An edge is Edge(kind, d, child): kind is XI (a noise leaf), INT (the kernel, child = the integrated tree) or the
name of a deterministic field (a leaf); d is the spatial derivative multi-index applied to the edge. An Edge is
a tuple, so a tree written out as plain (kind, d, child) tuples is the same tree.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

XI, INT = "xi", "I"


class Edge(NamedTuple):
    kind: str
    d: tuple
    child: tuple = ()

    @property
    def is_field(self):
        return self.kind not in (XI, INT)

    def __repr__(self):                       # as a plain tuple: trees label saved counterterms by their repr
        return repr(tuple(self))


def xi(dim):
    return (Edge(XI, (0,) * dim),)


def field(name, d):
    return (Edge(name, tuple(d)),)


def integral(tree, d):
    return (Edge(INT, tuple(d), tree),)


def product(*trees):
    return tuple(sorted(edge for tree in trees for edge in tree))


def degree(tree, degrees):
    """Sum of the edge degrees; ``degrees`` maps XI, INT and every field name to its degree."""
    return sum((Fraction(degrees[kind]) - sum(d) + (degree(child, degrees) if kind == INT else 0)
                for kind, d, child in tree), Fraction(0))


def noises(tree):
    return sum(1 if kind == XI else noises(child) for kind, _, child in tree)


@lru_cache(maxsize=None)
def cuts(tree):
    """{(kept, cut, inner): multiplicity} over all cuts of ``tree``.

    A cut keeps some edges of the root and, recursively, some edges of the child of every kept kernel edge.
    ``kept`` is the kept tree (it contains the root), ``cut`` is the product of the edges cut off, and ``inner``
    says whether an edge was cut off below the root. The result must not be modified.
    """
    result = Counter({((), (), False): 1})
    for edge in tree:
        kind, d, child = edge
        options = Counter({((), (edge,), False): 1})                      # cut the edge off
        if kind == INT:                                                    # or keep it with a cut of its child
            for (kept, cut, inner), m in cuts(child).items():
                options[((Edge(INT, d, kept),), cut, inner or bool(cut))] += m
        else:
            options[((edge,), (), False)] += 1
        new = Counter()
        for (kept, cut, inner), m in result.items():
            for (edge_kept, edge_cut, edge_inner), k in options.items():
                new[(kept + edge_kept, cut + edge_cut, inner or edge_inner)] += m * k
        result = new
    ordered = Counter()
    for (kept, cut, inner), m in result.items():
        ordered[(tuple(sorted(kept)), tuple(sorted(cut)), inner)] += m
    return ordered
