"""Typed trees: each tree is one channel of the model feature vector, named ``str(tree)``.

    psi = I(xi)
    trees = [psi, psi**2, I(psi**2), xi * psi, I(Dx(psi)**2), u0]

``xi`` is the noise, ``I(t)`` the solution of the heat equation with source ``t``, ``u0`` the initial condition
carried by the heat flow, and ``Dx``, ``Dy``, ``Dz`` spatial derivatives. The types follow the grammar of the
trees, so a type checker refuses what is not a tree (``xi * xi``, ``xi**2``, ``Dx(xi)``, ``Dx(psi**2)``) and the
same expressions raise a TypeError that says why.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Tuple, TypeVar, Union, overload

from .bphz import field, integral, product
from .bphz import xi as _noise_tree

_AXES = "xyz"
_SMOOTH = "I(...), u0, Dx(...) and their products"


class Tree:
    """One MFV channel. Build trees from xi, u0, Field, I, Dx, Dy, Dz, * and **."""

    __slots__ = ()

    def __str__(self) -> str:
        raise NotImplementedError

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
        if isinstance(other, Noise):
            return NoisyProduct(_factors(self))
        if isinstance(other, NoisyProduct):
            return NoisyProduct(_sorted(_factors(self) + other.factors))
        if isinstance(other, _Smooth):
            return Product(_sorted(_factors(self) + _factors(other)))
        return NotImplemented

    def __pow__(self, power: int) -> Product:
        if type(power) is not int or power < 1:
            raise ValueError(f"A power of a tree must be a positive integer, not {power!r}.")
        return Product(_sorted(_factors(self) * power))


@dataclass(frozen=True, repr=False)
class Noise(Tree):
    """The noise xi. It can be integrated, I(xi), or multiply smooth trees, xi * I(xi); nothing else."""

    def __str__(self) -> str:
        return "xi"

    def __mul__(self, other: Smooth) -> NoisyProduct:
        if isinstance(other, _Smooth):
            return NoisyProduct(_factors(other))
        if isinstance(other, (Noise, NoisyProduct)):
            raise TypeError(f"xi * {other} is not a tree: a product holds at most one xi. "
                            f"The noise multiplies only {_SMOOTH}.")
        return NotImplemented

    if not TYPE_CHECKING:                       # invisible to type checkers, which report xi**n as unsupported
        def __pow__(self, power):
            raise TypeError(f"xi**{power} is not a tree: a product holds at most one xi. Use I(xi)**{power}.")


@dataclass(frozen=True, repr=False)
class Convolved(_Smooth):
    """I(source), the heat integral of ``source``, differentiated ``d[axis]`` times along each axis."""

    source: Tree
    d: Tuple[int, ...] = ()

    def __str__(self) -> str:
        return _derivative_prefix(self.d) + f"I[{self.source}]"


@dataclass(frozen=True, repr=False)
class Field(_Smooth):
    """A deterministic field, supplied to ``build(fields={name: path})``. ``u0`` is the built-in one: the
    initial condition carried by the heat flow of the scheme."""

    name: str
    d: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or self.name in ("xi", "I"):
            raise ValueError(f"A field needs a name other than 'xi' and 'I', not {self.name!r}.")

    def __str__(self) -> str:
        return _derivative_prefix(self.d) + self.name


@dataclass(frozen=True, repr=False)
class Product(_Smooth):
    """A product of smooth trees, as made by * and **."""

    factors: Tuple[Smooth, ...]

    def __str__(self) -> str:
        return _product_name(self.factors)


@dataclass(frozen=True, repr=False)
class NoisyProduct(Tree):
    """xi times smooth trees (multiplicative noise). It can be integrated or multiplied by smooth trees."""

    factors: Tuple[Smooth, ...]

    def __str__(self) -> str:
        return f"xi * {_product_name(self.factors)}"

    def __mul__(self, other: Smooth) -> NoisyProduct:
        if isinstance(other, _Smooth):
            return NoisyProduct(_sorted(self.factors + _factors(other)))
        if isinstance(other, (Noise, NoisyProduct)):
            raise TypeError(f"({self}) * {other} is not a tree: a product holds at most one xi.")
        return NotImplemented

    if not TYPE_CHECKING:
        def __pow__(self, power):
            raise TypeError(f"({self})**{power} is not a tree: a product holds at most one xi.")


Smooth = Union[Convolved, Field, Product]
Differentiable = TypeVar("Differentiable", Convolved, Field)

xi = Noise()
u0 = Field("u0")


def I(source: Tree) -> Convolved:  # noqa: E743  (the name of the heat integral in the theory)
    """The solution of the heat equation with source ``source`` and zero initial condition."""
    if not isinstance(source, Tree):
        raise TypeError(f"I takes a tree built from xi, u0, I, Dx, ..., not {type(source).__name__}.")
    return Convolved(source)


def D(tree: Differentiable, axis: int) -> Differentiable:
    """The derivative along spatial axis ``axis`` (0, 1, 2) of I(...) or of a field."""
    if not isinstance(tree, (Convolved, Field)):
        name = f"D{_AXES[axis]}" if axis in (0, 1, 2) else f"D(..., {axis})"
        if isinstance(tree, Noise):
            hint = f"the noise. Use {name}(I(xi))."
        elif isinstance(tree, (Product, NoisyProduct)):
            hint = "a product. Differentiate its factors."
        else:
            hint = f"{type(tree).__name__}."
        raise TypeError(f"{name}({tree}): only I(...) and fields can be differentiated, not {hint}")
    if type(axis) is not int or axis < 0:
        raise ValueError(f"The axis must be a non-negative integer, not {axis!r}.")
    d = list(tree.d) + [0] * (axis + 1 - len(tree.d))
    d[axis] += 1
    return replace(tree, d=tuple(d))


def Dx(tree: Differentiable) -> Differentiable:
    """The derivative along the first spatial axis of I(...) or of a field."""
    return D(tree, 0)


def Dy(tree: Differentiable) -> Differentiable:
    """The derivative along the second spatial axis of I(...) or of a field."""
    return D(tree, 1)


def Dz(tree: Differentiable) -> Differentiable:
    """The derivative along the third spatial axis of I(...) or of a field."""
    return D(tree, 2)


# ---------------------------------------------------------------------------------------------------- internals
def _factors(tree: _Smooth) -> Tuple[Smooth, ...]:
    return tree.factors if isinstance(tree, Product) else (tree,)  # type: ignore[return-value]


def _sorted(factors: Tuple[Smooth, ...]) -> Tuple[Smooth, ...]:
    return tuple(sorted(factors, key=str))


def _derivative_prefix(d: Tuple[int, ...]) -> str:
    parts = []
    for axis, order in enumerate(d):
        if order:
            name = f"D{_AXES[axis]}" if axis < len(_AXES) else f"D{axis}"
            parts.append(name if order == 1 else f"{name}^{order}")
    return "".join(part + " " for part in parts)


def _product_name(factors: Tuple[Smooth, ...]) -> str:
    names = [str(factor) for factor in factors]
    parts = []
    for name in sorted(set(names), key=names.index):
        power = names.count(name)
        parts.append(name if power == 1 else f"({name})^{power}" if " " in name else f"{name}^{power}")
    return " * ".join(parts)


def _index(tree: Union[Convolved, Field], dim: int) -> Tuple[int, ...]:
    if any(tree.d[dim:]):
        axis = max(i for i, order in enumerate(tree.d) if order)
        raise ValueError(f"{tree} differentiates along axis {_AXES[axis] if axis < 3 else axis}, "
                         f"but the grid has {dim} spatial {'axis' if dim == 1 else 'axes'}.")
    return tuple(tree.d[:dim]) + (0,) * (dim - len(tree.d[:dim]))


def compile_tree(tree: Tree, dim: int) -> tuple:
    """The tree as the nested tuples of renormalised_mfv.bphz, on a grid with ``dim`` spatial axes."""
    if isinstance(tree, Noise):
        return _noise_tree(dim)
    if isinstance(tree, Convolved):
        return integral(compile_tree(tree.source, dim), _index(tree, dim))
    if isinstance(tree, Field):
        return field(tree.name, _index(tree, dim))
    if isinstance(tree, Product):
        return product(*(compile_tree(factor, dim) for factor in tree.factors))
    if isinstance(tree, NoisyProduct):
        return product(_noise_tree(dim), *(compile_tree(factor, dim) for factor in tree.factors))
    raise TypeError(f"Not a tree: {tree!r}.")


def fields_of(tree: Tree) -> set:
    """Names of the fields in ``tree``."""
    if isinstance(tree, Field):
        return {tree.name}
    if isinstance(tree, Convolved):
        return fields_of(tree.source)
    if isinstance(tree, (Product, NoisyProduct)):
        return set().union(*(fields_of(factor) for factor in tree.factors))
    return set()


def subtrees(tree: Tree) -> list:
    """``tree`` and every tree inside it."""
    inner: list = []
    if isinstance(tree, Convolved):
        inner = subtrees(tree.source)
    elif isinstance(tree, (Product, NoisyProduct)):
        inner = [sub for factor in tree.factors for sub in subtrees(factor)]
    return [tree] + inner


def has_derivative(tree: Tree) -> bool:
    if isinstance(tree, (Convolved, Field)) and any(tree.d):
        return True
    if isinstance(tree, Convolved):
        return has_derivative(tree.source)
    if isinstance(tree, (Product, NoisyProduct)):
        return any(has_derivative(factor) for factor in tree.factors)
    return False
