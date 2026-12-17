"""from_grid: bind typed trees to a grid, a noise law and a solver.

    features = from_grid([psi, psi**2, I(psi**2)], T, X, Y, noise="white", truncation=9, scale=1.0,
                         solver="stabilised", substeps=5)

Options are string literals. Overloads per grid dimension and noise law say which options apply, so a type
checker rejects KPZ noise in 2D, a truncation for lattice noise, or a boundary condition in 2D.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Literal, Sequence, Union, overload

import numpy as np
import torch

from .bphz import has_derivative
from .mfv.features import Features
from .mfv.schemes import scheme_1d, scheme_2d, scheme_lattice
from .symbols import Tree, check_trees

AxisLike = Union[Sequence[float], np.ndarray, torch.Tensor]
NoiseLaw = Literal["white", "kpz", "lattice"]
Solver = Literal["nors", "stabilised", "hopf-cole"]
Boundary = Literal["periodic", "dirichlet", "neumann"]
Derivative = Literal["backward", "centred"]

_LAWS = ("white", "kpz", "lattice", None)
_SOLVERS = ("nors", "stabilised", "hopf-cole")
_BOUNDARIES = ("periodic", "dirichlet", "neumann")
# By default the noise has degree just below −(d+2)/2, so that trees of degree 0 (logarithmically divergent) get
# counterterms.
KAPPA = Fraction(1, 100)


# ---------------------------------------------------------------------------------------------------- from_grid
@overload    # 1D, sin/cos noise
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, /, *, noise: Literal["white", "kpz"],
              truncation: int, scale: float, solver: Solver = "nors",
              substeps: int | None = None, boundary: Boundary = "periodic",
              derivative: Derivative | None = None, eps: float = 1.0, kappa: Fraction | int = KAPPA,
              dtype: torch.dtype = torch.float64) -> Features: ...
@overload    # 1D, lattice noise or none
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, /, *, noise: Literal["lattice"] | None,
              scale: float, solver: Solver = "nors", substeps: int | None = None, boundary: Boundary = "periodic",
              derivative: Derivative | None = None, eps: float = 1.0, kappa: Fraction | int = KAPPA,
              dtype: torch.dtype = torch.float64) -> Features: ...
@overload    # 2D, sin/cos noise
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, Y: AxisLike, /, *, noise: Literal["white"],
              truncation: int | tuple[int, int], period: float | tuple[float, float] | None = None,
              scale: float, solver: Solver = "nors", substeps: int | None = None,
              derivative: Derivative | None = None, eps: float = 1.0, kappa: Fraction | int = KAPPA,
              dtype: torch.dtype = torch.float64) -> Features: ...
@overload    # 2D, lattice noise or none
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, Y: AxisLike, /, *,
              noise: Literal["lattice"] | None, scale: float, solver: Solver = "nors",
              substeps: int | None = None, derivative: Derivative | None = None, eps: float = 1.0,
              kappa: Fraction | int = KAPPA,
              dtype: torch.dtype = torch.float64) -> Features: ...
@overload    # 3D and up: lattice noise
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, Y: AxisLike, Z: AxisLike, /, *more: AxisLike,
              noise: Literal["lattice"], scale: float, solver: Solver = "nors", substeps: int | None = None,
              eps: float = 1.0, kappa: Fraction | int = KAPPA, dtype: torch.dtype = torch.float64) -> Features: ...
def from_grid(trees: Sequence[Tree], T: AxisLike, /, *axes: AxisLike, noise: NoiseLaw | None,
              truncation: int | tuple[int, int] | None = None, period: float | tuple[float, float] | None = None,
              scale: float, solver: Solver = "nors",
              substeps: int | None = None, boundary: Boundary = "periodic",
              derivative: Derivative | None = None, eps: float = 1.0, kappa: Fraction | int = KAPPA,
              dtype: torch.dtype = torch.float64) -> Features:
    """Features of ``trees`` on the grid T × axes, one channel per tree in the given order.

    noise         the law of the noise: "white" (1D, 2D) or "kpz" (1D), sin/cos noise as the generators'
                  WN_space_time and WN_space_time_KPZ; "lattice", one independent value per grid cell, in any
                  dimension; None for raw features only.
    truncation    "white" and "kpz": the generator's J, J + 1 modes in 1D, J per axis in 2D (an int or a pair).
    period        2D "white": the period of the noise along each axis (a number or a pair). By default the period
                  of the grid, the number of stored points times the spacing; give it for data whose generator
                  used another, such as the Phi42 data of the paper (32 points on [0, 1], period 1).
    scale         the noise amplitude σ: rates are σ (W_n − W_{n−1}) / dt.
    solver        "nors", the discretization of the published NORS runs; "stabilised", the solver of the data;
                  "hopf-cole" (1D), stabilised for the logarithm of a stochastic heat equation.
    substeps      "stabilised" and "hopf-cole": implicit steps between two stored times.
    boundary      1D: "periodic", "dirichlet" or "neumann". 2D and lattice grids are periodic.
                  A periodic axis holds the distinct points of a ring: do not repeat the first point at the end.
                  "dirichlet" and "neumann" grids store both endpoints.
    derivative    the difference for Dx, Dy: "backward" (the 1D default) or "centred" (the 2D default).
    eps           diffusion coefficient.
    kappa         the noise has degree −(d+2)/2 − kappa. Trees of negative degree get counterterms, so with the
                  default 1/100 trees of degree 0 do too; kappa=0 leaves them raw.
    dtype         float64, or float32 without a noise law (cast the result otherwise).
    """
    dim = len(axes)
    trees = check_trees(trees, dim)
    _check(trees, dim, noise, truncation, solver, substeps, boundary, derivative)
    if period is not None and (dim != 2 or noise != "white"):
        raise ValueError("period describes 2D noise='white'.")
    if noise == "lattice":
        scheme = scheme_lattice(T, axes, scale=scale, substeps=substeps or 1, eps=eps)
    else:
        law: dict[str, Any] = dict(noise=noise, truncation=truncation, scale=scale, solver=solver,
                                   substeps=substeps, derivative=derivative, eps=eps, dtype=dtype)
        if dim == 1:
            scheme = scheme_1d(T, *axes, boundary=boundary, **law)
        else:
            scheme = scheme_2d(T, *axes, period=period, **law)
    return Features(trees, scheme, noise_degree=Fraction(-(dim + 2), 2) - Fraction(kappa),
                    scale=scale, product_rule=solver == "hopf-cole", eps=eps,
                    dtype=dtype)


def _one_of(name: str, value: object, allowed: Sequence[object]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(map(repr, allowed))}, not {value!r}.")


def _check(trees: Sequence[Tree], dim: int, noise: object, truncation: object, solver: object,
           substeps: object, boundary: object, derivative: object) -> None:
    if dim == 0:
        raise TypeError("Give the time axis T and at least one spatial axis.")
    _one_of("noise", noise, _LAWS)
    _one_of("solver", solver, _SOLVERS)
    _one_of("boundary", boundary, _BOUNDARIES)
    _one_of("derivative", derivative, (None, "backward", "centred"))

    if noise == "kpz" and dim != 1:
        raise ValueError(f"noise='kpz' is defined in 1D only. On a {dim}D grid use "
                         f"{'white or ' if dim == 2 else ''}'lattice'.")
    if noise == "white" and dim > 2:
        raise ValueError(f"noise='white' is defined in 1D and 2D. On a {dim}D grid use 'lattice'.")
    if noise is None and dim > 2:
        raise ValueError(f"A {dim}D grid needs noise='lattice'.")
    if noise in ("white", "kpz"):
        if truncation is None:
            raise ValueError(f"noise={noise!r} needs truncation=J, the generator's truncation.")
        if dim == 1 and type(truncation) is not int:
            raise ValueError("In 1D the truncation is one integer J (J + 1 modes).")
    elif truncation is not None:
        raise ValueError(f"truncation describes 'white' and 'kpz' noise, not noise={noise!r}.")

    if solver == "nors":
        if substeps is not None:
            raise ValueError("substeps is for solver='stabilised' or 'hopf-cole', not 'nors'.")
    else:
        if type(substeps) is not int or substeps < 1:
            raise ValueError(f"solver={solver!r} needs substeps, a positive integer, not {substeps!r}.")
    if solver == "hopf-cole" and (dim != 1 or noise is None):
        raise ValueError("solver='hopf-cole' needs a 1D grid and a noise law.")

    if dim > 1 and boundary != "periodic":
        raise ValueError(f"A {dim}D grid is periodic: boundary is a 1D option.")
    if noise == "lattice":
        if boundary != "periodic":
            raise ValueError("noise='lattice' needs a periodic grid.")
        if any(has_derivative(tree.edges) for tree in trees):
            raise ValueError("Lattice grids have no spatial derivative: remove Dx, Dy and Dz from the trees.")
