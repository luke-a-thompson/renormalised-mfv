"""Typed trees: each tree is one channel of the model feature vector, named ``str(tree)``.

    psi = I(xi)
    trees = [psi, psi**2, I(psi**2), xi * psi, I(Dx(psi)**2), u0]

``xi`` is the noise, ``I(t)`` the solution of the heat equation with source ``t``, ``u0`` the initial condition
carried by the heat flow, and ``Dx``, ``Dy``, ``Dz`` spatial derivatives. The types follow the grammar of the
trees, so a type checker refuses what is not a tree (``xi * xi``, ``xi**2``, ``Dx(xi)``, ``Dx(psi**2)``) and the
same expressions raise a TypeError that says why.

Every typed tree wraps the same tree in the form of renormalised_mfv.bphz, ``tree.edges``; the types only say
which operations make sense.
"""
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, List, Sequence, Tuple, TypeVar, Union, overload

from .bphz import trees as _trees

_SMOOTH = "I(...), u0, Dx(...) and their products"


class Tree:
    """One MFV channel. Build trees from xi, u0, Field, I, Dx, Dy, Dz, * and **."""

    __slots__ = ("edges",)

    def __init__(self, edges: tuple) -> None:
        self.edges = edges

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Tree) and self.edges == other.edges

    def __hash__(self) -> int:
        return hash(self.edges)

    def __str__(self) -> str:
        return _trees.name(self.edges)

    def __repr__(self) -> str:
        return str(self)


class _Smooth(Tree):
    """A tree without a bare noise at its root: it can be multiplied and raised to powers."""

    __slots__ = ()

    @overload
    def __mul__(self, other: Noise) -> NoisyProduct: ...
    @overload
    def __mul__(self, other: NoisyProduct) -> NoisyProduct: ...
    @overload
    def __mul__(self, other: Smooth) -> Product: ...
    def __mul__(self, other: object) -> Product | NoisyProduct:
        if isinstance(other, (Noise, NoisyProduct)):
            return NoisyProduct(_trees.product(self.edges, other.edges))
        if isinstance(other, _Smooth):
            return Product(_trees.product(self.edges, other.edges))
        return NotImplemented

    def __pow__(self, power: int) -> Product:
        if type(power) is not int or power < 1:
            raise ValueError(f"A power of a tree must be a positive integer, not {power!r}.")
        return Product(_trees.product(*[self.edges] * power))


class _Noisy(Tree):
    """A tree with the noise at its root. A product holds at most one xi, so it multiplies only smooth trees."""

    __slots__ = ()

    def __mul__(self, other: Smooth) -> NoisyProduct:
        if isinstance(other, _Smooth):
            return NoisyProduct(_trees.product(self.edges, other.edges))
        if isinstance(other, _Noisy):
            left = str(self) if isinstance(self, Noise) else f"({self})"
            raise TypeError(f"{left} * {other} is not a tree: a product holds at most one xi. "
                            f"The noise multiplies only {_SMOOTH}.")
        return NotImplemented

    if not TYPE_CHECKING:                       # invisible to type checkers, which report xi**n as unsupported
        def __pow__(self, power):
            hint = f" Use I(xi)**{power}." if isinstance(self, Noise) else ""
            left = str(self) if isinstance(self, Noise) else f"({self})"
            raise TypeError(f"{left}**{power} is not a tree: a product holds at most one xi.{hint}")


class Noise(_Noisy):
    """The noise xi. It can be integrated, I(xi), or multiply smooth trees, xi * I(xi); nothing else."""

    __slots__ = ()

    def __init__(self) -> None:
        super().__init__(_trees.xi())


class NoisyProduct(_Noisy):
    """xi times smooth trees (multiplicative noise). It can be integrated or multiplied by smooth trees."""

    __slots__ = ()


class Convolved(_Smooth):
    """I(source), the heat integral of a tree, possibly differentiated."""

    __slots__ = ()


class Field(_Smooth):
    """A deterministic field, supplied to ``build(fields={name: path})``, possibly differentiated. ``u0`` is the
    built-in one: the initial condition carried by the heat flow of the scheme."""

    __slots__ = ()

    def __init__(self, name: str, d: Tuple[int, ...] = ()) -> None:
        if not isinstance(name, str) or not name or name in (_trees.XI, _trees.INT):
            raise ValueError(f"A field needs a name other than 'xi' and 'I', not {name!r}.")
        super().__init__(_trees.field(name, d))


class Product(_Smooth):
    """A product of smooth trees, as made by * and **."""

    __slots__ = ()


Smooth = Union[Convolved, Field, Product]
Differentiable = TypeVar("Differentiable", Convolved, Field)

xi = Noise()
u0 = Field("u0")


def I(source: Tree) -> Convolved:  # noqa: E743  (the name of the heat integral in the theory)
    """The solution of the heat equation with source ``source`` and zero initial condition."""
    if not isinstance(source, Tree):
        raise TypeError(f"I takes a tree built from xi, u0, I, Dx, ..., not {type(source).__name__}.")
    return Convolved(_trees.integral(source.edges))


def D(tree: Differentiable, axis: int) -> Differentiable:
    """The derivative along spatial axis ``axis`` (0, 1, 2) of I(...) or of a field."""
    if not isinstance(tree, (Convolved, Field)):
        name = f"D{'xyz'[axis]}" if axis in (0, 1, 2) else f"D(..., {axis})"
        if isinstance(tree, Noise):
            hint = f"the noise. Use {name}(I(xi))."
        elif isinstance(tree, (Product, NoisyProduct)):
            hint = "a product. Differentiate its factors."
        else:
            hint = f"{type(tree).__name__}."
        raise TypeError(f"{name}({tree}): only I(...) and fields can be differentiated, not {hint}")
    if type(axis) is not int or axis < 0:
        raise ValueError(f"The axis must be a non-negative integer, not {axis!r}.")
    (kind, d, child), = tree.edges
    orders = list(d) + [0] * (axis + 1 - len(d))
    orders[axis] += 1
    derived = copy.copy(tree)
    derived.edges = (_trees.Edge(kind, tuple(orders), child),)
    return derived


def Dx(tree: Differentiable) -> Differentiable:
    """The derivative along the first spatial axis of I(...) or of a field."""
    return D(tree, 0)


def Dy(tree: Differentiable) -> Differentiable:
    """The derivative along the second spatial axis of I(...) or of a field."""
    return D(tree, 1)


def Dz(tree: Differentiable) -> Differentiable:
    """The derivative along the third spatial axis of I(...) or of a field."""
    return D(tree, 2)


def check_trees(trees: Sequence[Tree], dim: int) -> List[Tree]:
    """``trees`` as a list, after checking that they are distinct trees that fit a grid with ``dim`` spatial axes."""
    trees = list(trees)
    if not trees:
        raise ValueError("Give at least one tree.")
    seen: dict = {}
    for i, tree in enumerate(trees):
        if not isinstance(tree, Tree):
            raise TypeError(f"trees[{i}] is a {type(tree).__name__}, not a tree built from xi, u0, I, Dx, ...")
        if tree in seen:
            raise ValueError(f"trees[{seen[tree]}] and trees[{i}] are the same tree, {tree}.")
        seen[tree] = i
        axis = max(len(edge.d) for edge in _trees.walk(tree.edges)) - 1
        if axis >= dim:
            raise ValueError(f"{tree} differentiates along axis {'xyz'[axis] if axis < 3 else axis}, "
                             f"but the grid has {dim} spatial {'axis' if dim == 1 else 'axes'}.")
    return trees
