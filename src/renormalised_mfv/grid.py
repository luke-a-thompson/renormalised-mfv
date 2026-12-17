"""from_grid: bind typed trees to a grid, a noise law and a solver.

    features = from_grid([psi, psi**2, I(psi**2)], T, X, Y, noise="white", truncation=9, scale=1.0,
                         solver="stabilised", substeps=5)

Options are string literals. Overloads per grid dimension and noise law say which options apply, so a type
checker rejects KPZ noise in 2D, a truncation for lattice noise, or a boundary condition in 2D.
"""
from __future__ import annotations

from fractions import Fraction
from os import PathLike
from typing import Any, Literal, Sequence, TypedDict, Union, overload

import numpy as np
import torch

from .bphz import has_derivative
from .mfv.features import Features
from .mfv.schemes import scheme_1d, scheme_2d, scheme_lattice
from .mfv.solver import read_solver
from .symbols import Tree, check_trees

AxisLike = Union[Sequence[float], np.ndarray, torch.Tensor]
Degree = Union[int, str, Fraction]
NoiseLaw = Literal["white", "kpz", "lattice"]
Solver = Literal["nors", "stabilised", "hopf-cole"]
Boundary = Literal["periodic", "dirichlet", "neumann"]
Stencil = Literal["backward", "centred"]
Taylor = Literal["raise", "ignore"]

_LAWS = ("white", "kpz", "lattice", None)
_SOLVERS = ("nors", "stabilised", "hopf-cole")
_BOUNDARIES = ("periodic", "dirichlet", "neumann")


class SolverSpec(TypedDict):
    """The solver of a data file, to unpack into from_grid: from_grid(..., **solver_of(path))."""

    solver: Literal["stabilised", "hopf-cole"]
    substeps: int


def solver_of(data_path: str | PathLike) -> SolverSpec:
    """The solver recorded beside a data file in <file>.solver.json (see renormalised_mfv.mfv.solver)."""
    facts = read_solver(data_path)
    return SolverSpec(solver="hopf-cole" if facts["hopf_cole"] else "stabilised", substeps=facts["substeps"])


# ---------------------------------------------------------------------------------------------------- from_grid
@overload    # 1D, sin/cos noise
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, /, *, noise: Literal["white", "kpz"],
              truncation: int, domain: float | None = None, scale: float, solver: Solver = "nors",
              substeps: int | None = None, boundary: Boundary = "periodic", ic_boundary: Boundary | None = None,
              stencil: Stencil | None = None, eps: float = 1.0, kappa: Degree = "1/100",
              scaled_input: bool = False, taylor: Taylor = "raise", dtype: torch.dtype = torch.float64) -> Features: ...
@overload    # 1D, lattice noise or none
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, /, *, noise: Literal["lattice"] | None,
              scale: float, solver: Solver = "nors", substeps: int | None = None, boundary: Boundary = "periodic",
              ic_boundary: Boundary | None = None, stencil: Stencil | None = None, eps: float = 1.0,
              kappa: Degree = "1/100", scaled_input: bool = False, taylor: Taylor = "raise",
              dtype: torch.dtype = torch.float64) -> Features: ...
@overload    # 2D, sin/cos noise
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, Y: AxisLike, /, *, noise: Literal["white"],
              truncation: int | tuple[int, int], domain: float | tuple[float, float] | None = None,
              scale: float, solver: Solver = "nors", substeps: int | None = None,
              stencil: Stencil | None = None, eps: float = 1.0, kappa: Degree = "1/100",
              scaled_input: bool = False, taylor: Taylor = "raise", dtype: torch.dtype = torch.float64) -> Features: ...
@overload    # 2D, lattice noise or none
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, Y: AxisLike, /, *,
              noise: Literal["lattice"] | None, scale: float, solver: Solver = "nors",
              substeps: int | None = None, stencil: Stencil | None = None, eps: float = 1.0,
              kappa: Degree = "1/100", scaled_input: bool = False, taylor: Taylor = "raise",
              dtype: torch.dtype = torch.float64) -> Features: ...
@overload    # 3D and up: lattice noise
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, Y: AxisLike, Z: AxisLike, /, *more: AxisLike,
              noise: Literal["lattice"], scale: float, solver: Solver = "nors", substeps: int | None = None,
              eps: float = 1.0, kappa: Degree = "1/100", scaled_input: bool = False, taylor: Taylor = "raise",
              dtype: torch.dtype = torch.float64) -> Features: ...
def from_grid(trees: Sequence[Tree], T: AxisLike, /, *axes: AxisLike, noise: NoiseLaw | None,
              truncation: int | tuple[int, int] | None = None,
              domain: float | tuple[float, float] | None = None, scale: float, solver: Solver = "nors",
              substeps: int | None = None, boundary: Boundary = "periodic", ic_boundary: Boundary | None = None,
              stencil: Stencil | None = None, eps: float = 1.0, kappa: Degree = "1/100",
              scaled_input: bool = False, taylor: Taylor = "raise", dtype: torch.dtype = torch.float64) -> Features:
    """Features of ``trees`` on the grid T × axes, one channel per tree in the given order.

    noise         the law of the noise: "white" (1D, 2D) or "kpz" (1D), sin/cos noise as the generators'
                  WN_space_time and WN_space_time_KPZ; "lattice", one independent value per grid cell, in any
                  dimension; None for raw features only.
    truncation    "white" and "kpz": the generator's J, J + 1 modes in 1D, J per axis in 2D (an int or a pair).
    domain        "white" and "kpz": the generator's domain length (a pair in 2D) when the grid is a spatial
                  subsample; by default the grid's own extent.
    scale         the noise amplitude σ: rates are σ (W_n − W_{n−1}) / dt.
    solver        "nors", the discretization of the published NORS runs; "stabilised", the solver of the data;
                  "hopf-cole" (1D), stabilised for the logarithm of a stochastic heat equation.
                  ``**solver_of(data_path)`` gives solver and substeps.
    substeps      "stabilised" and "hopf-cole": implicit steps between two stored times.
    boundary      1D: "periodic", "dirichlet" or "neumann". 2D and lattice grids are periodic.
    ic_boundary   1D, "nors": boundary for the heat flow of u0; by default ``boundary``.
    stencil       spatial derivative: None for the grid's default (1D backward; 2D the centred difference on
                  distinct periodic points), "backward" or "centred" for the NORS endpoint stencils of grids that
                  store both endpoints.
    eps           diffusion coefficient.
    kappa         noise degree −(d+2)/2 − kappa; kappa > 0 makes trees of degree 0 (logarithmically divergent)
                  receive counterterms. The heat kernel has degree 2.
    scaled_input  W already carries σ.
    taylor        "raise" refuses counterterms that would need derivative counterterms; "ignore" keeps the leading one.
    dtype         float64, or float32 without a noise law (cast with build_batches(output_dtype=...) otherwise).
    """
    dim = len(axes)
    trees = check_trees(trees, dim)
    _check(trees, dim, noise, truncation, domain, solver, substeps, boundary, ic_boundary, stencil)
    if noise == "lattice":
        scheme = scheme_lattice(T, axes, scale=scale, substeps=substeps or 1, eps=eps)
    else:
        law: dict[str, Any] = dict(noise=noise, truncation=truncation, domain=domain, scale=scale, solver=solver,
                                   substeps=substeps, stencil=stencil, eps=eps, dtype=dtype)
        if dim == 1:
            scheme = scheme_1d(T, *axes, boundary=boundary, ic_boundary=ic_boundary, **law)
        else:
            scheme = scheme_2d(T, *axes, **law)
    return Features(trees, scheme, noise_degree=Fraction(-(dim + 2), 2) - Fraction(str(kappa)),
                    scale=1.0 if scaled_input else scale, taylor=taylor, product_rule=solver == "hopf-cole", eps=eps,
                    dtype=dtype)


def _one_of(name: str, value: object, allowed: Sequence[object]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(map(repr, allowed))}, not {value!r}.")


def _check(trees: Sequence[Tree], dim: int, noise: object, truncation: object, domain: object, solver: object,
           substeps: object, boundary: object, ic_boundary: object, stencil: object) -> None:
    if dim == 0:
        raise TypeError("Give the time axis T and at least one spatial axis.")
    _one_of("noise", noise, _LAWS)
    _one_of("solver", solver, _SOLVERS)
    _one_of("boundary", boundary, _BOUNDARIES)
    _one_of("ic_boundary", ic_boundary, (None,) + _BOUNDARIES)
    _one_of("stencil", stencil, (None, "backward", "centred"))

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
    elif truncation is not None or domain is not None:
        raise ValueError(f"truncation and domain describe 'white' and 'kpz' noise, not noise={noise!r}.")

    if solver == "nors":
        if substeps is not None:
            raise ValueError("substeps is for solver='stabilised' or 'hopf-cole', not 'nors'.")
    else:
        if type(substeps) is not int or substeps < 1:
            raise ValueError(f"solver={solver!r} needs substeps, a positive integer, not {substeps!r}.")
        if ic_boundary not in (None, boundary):
            raise ValueError(f"solver={solver!r} uses one boundary condition: drop ic_boundary.")
    if solver == "hopf-cole" and (dim != 1 or noise is None):
        raise ValueError("solver='hopf-cole' needs a 1D grid and a noise law.")

    if dim > 1 and (boundary != "periodic" or ic_boundary not in (None, "periodic")):
        raise ValueError(f"A {dim}D grid is periodic: boundary and ic_boundary are 1D options.")
    if noise == "lattice":
        if boundary != "periodic" or ic_boundary not in (None, "periodic"):
            raise ValueError("noise='lattice' needs a periodic grid.")
        if any(has_derivative(tree.edges) for tree in trees):
            raise ValueError("Lattice grids have no derivative stencil: remove Dx, Dy and Dz from the trees.")
