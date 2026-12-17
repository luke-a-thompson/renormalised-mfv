"""from_grid: bind typed trees to a grid, a noise law and a solver.

    features = from_grid([psi, psi**2, I(psi**2)], T, X, Y, noise=WhiteNoise(9), scale=1.0, solver=Stabilised(5))

The noise law and the solver are typed objects, and each grid dimension accepts only the ones defined on it.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from os import PathLike
from typing import Dict, Literal, Optional, Sequence, Tuple, Union, overload

import numpy as np
import torch

from .bphz import INT, XI
from .mfv.features import Features
from .mfv.solver import read_solver
from .symbols import Tree, compile_tree, fields_of, has_derivative, subtrees

AxisLike = Union[Sequence[float], np.ndarray, torch.Tensor]
Boundary = Literal["P", "D", "N"]
Stencil = Literal["backward", "centred"]
Degree = Union[int, str, Fraction]


# ---------------------------------------------------------------------------------------------------- noise laws
@dataclass(frozen=True)
class WhiteNoise:
    """Sin/cos white noise, as the generators' WN_space_time.

    ``truncation`` is the generator's J: J + 1 modes in 1D, J modes per axis in 2D (an int or a pair).
    ``domain`` is the length of the generator's domain (a pair in 2D) when the grid is a spatial subsample;
    by default the grid's own extent.
    """

    truncation: Union[int, Tuple[int, int]]
    domain: Union[float, Tuple[float, float], None] = None


@dataclass(frozen=True)
class KPZNoise:
    """1D sin/cos noise with the mollifier weights of WN_space_time_KPZ; ``truncation`` and ``domain`` as for
    WhiteNoise."""

    truncation: int
    domain: Optional[float] = None


@dataclass(frozen=True)
class LatticeNoise:
    """One independent noise per grid cell, on a periodic grid of distinct points in any dimension."""


Noise1D = Union[WhiteNoise, KPZNoise, LatticeNoise, None]
Noise2D = Union[WhiteNoise, LatticeNoise, None]


# ---------------------------------------------------------------------------------------------------- solvers
@dataclass(frozen=True)
class NORS:
    """The discretization of the published NORS runs, independent of the solver of the data."""


@dataclass(frozen=True)
class Stabilised:
    """Follow the solver of the data: ``substeps`` implicit steps between two stored times."""

    substeps: int

    def __post_init__(self) -> None:
        _check_substeps(self.substeps)


@dataclass(frozen=True)
class HopfCole:
    """Stabilised, for data that are the logarithm of a stochastic heat equation (1D): gradient products are
    evaluated by the product rule."""

    substeps: int

    def __post_init__(self) -> None:
        _check_substeps(self.substeps)


def _check_substeps(substeps: object) -> None:
    if type(substeps) is not int or substeps < 1:
        raise ValueError(f"substeps must be a positive integer, not {substeps!r}.")


def solver_of(data_path: Union[str, PathLike]) -> Union[Stabilised, HopfCole]:
    """The solver recorded beside a data file in <file>.solver.json (see renormalised_mfv.mfv.solver)."""
    facts = read_solver(data_path)
    return HopfCole(facts["substeps"]) if facts["hopf_cole"] else Stabilised(facts["substeps"])


# ---------------------------------------------------------------------------------------------------- from_grid
@overload
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, /, *, noise: Noise1D, scale: float,
              solver: Union[NORS, Stabilised, HopfCole] = NORS(), boundary: Boundary = "P",
              ic_boundary: Optional[Boundary] = None, stencil: Optional[Stencil] = None, eps: float = 1.0,
              kappa: Degree = "1/100", scaled_input: bool = False, taylor: Literal["raise", "ignore"] = "raise",
              dtype: torch.dtype = torch.float64) -> Features: ...
@overload
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, Y: AxisLike, /, *, noise: Noise2D, scale: float,
              solver: Union[NORS, Stabilised] = NORS(), stencil: Optional[Stencil] = None, eps: float = 1.0,
              kappa: Degree = "1/100", scaled_input: bool = False, taylor: Literal["raise", "ignore"] = "raise",
              dtype: torch.dtype = torch.float64) -> Features: ...
@overload
def from_grid(trees: Sequence[Tree], T: AxisLike, X: AxisLike, Y: AxisLike, Z: AxisLike, /, *more: AxisLike,
              noise: LatticeNoise, scale: float, solver: Union[NORS, Stabilised] = NORS(), eps: float = 1.0,
              kappa: Degree = "1/100", scaled_input: bool = False, taylor: Literal["raise", "ignore"] = "raise",
              dtype: torch.dtype = torch.float64) -> Features: ...
def from_grid(trees: Sequence[Tree], T: AxisLike, /, *axes: AxisLike,
              noise: Union[WhiteNoise, KPZNoise, LatticeNoise, None], scale: float,
              solver: Union[NORS, Stabilised, HopfCole] = NORS(), boundary: Boundary = "P",
              ic_boundary: Optional[Boundary] = None, stencil: Optional[Stencil] = None, eps: float = 1.0,
              kappa: Degree = "1/100", scaled_input: bool = False, taylor: Literal["raise", "ignore"] = "raise",
              dtype: torch.dtype = torch.float64) -> Features:
    """Features of ``trees`` on the grid T × axes, one channel per tree in the given order.

    noise         the law of the noise: WhiteNoise, KPZNoise (1D), LatticeNoise, or None for raw features only.
    scale         the noise amplitude σ: rates are σ (W_n − W_{n−1}) / dt.
    solver        NORS(), Stabilised(substeps) or HopfCole(substeps) (1D); solver_of(data_path) reads it.
    boundary      1D boundary condition: "P" periodic, "D" Dirichlet, "N" Neumann. 2D and lattice grids are periodic.
    ic_boundary   1D boundary for the heat flow of u0; by default ``boundary``.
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
    trees = list(trees)
    dim = len(axes)
    _check(trees, dim, noise, solver, boundary, ic_boundary, stencil)
    graph = _Graph(trees, Fraction(-(dim + 2), 2) - Fraction(str(kappa)), stencil)
    law = {WhiteNoise: "white", KPZNoise: "kpz", LatticeNoise: "lattice", type(None): None}[type(noise)]
    options = dict(
        noise_truncation=getattr(noise, "truncation", None), noise_law=law,
        noise_domain_lengths=getattr(noise, "domain", None), noise_scale=scale, eps=eps,
        input_scaled=scaled_input, taylor=taylor, dtype=dtype,
        method="nors" if isinstance(solver, NORS) else "stabilised",
        substeps=None if isinstance(solver, NORS) else solver.substeps,
        hopf_cole=isinstance(solver, HopfCole))
    if dim == 1:
        options.update(boundary=boundary, ic_boundary=ic_boundary or boundary)
    return Features.from_grid(graph, T, *axes, **options)


class _Graph:
    """The graph protocol of Features for a list of typed trees."""

    initial_field = "u0"

    def __init__(self, trees: Sequence[Tree], noise_degree: Fraction, stencil: Optional[Stencil]):
        self._trees = {str(tree): tree for tree in trees}
        self.output_names = tuple(self._trees)
        self.noise_degree = noise_degree
        self.derivative_mode = {None: 0, "backward": 1, "centred": 2}[stencil]

    def to_trees(self, dim: int):
        # every subtree under its name, so that counterterms of inner trees are labelled too
        trees = {str(sub): compile_tree(sub, dim) for tree in self._trees.values() for sub in subtrees(tree)}
        degrees = {XI: self.noise_degree, INT: Fraction(2)}
        degrees.update((name, Fraction(2)) for tree in self._trees.values() for name in fields_of(tree))
        return trees, degrees


def _check(trees, dim, noise, solver, boundary, ic_boundary, stencil) -> None:
    if not trees:
        raise ValueError("Give at least one tree.")
    seen: Dict[str, int] = {}
    for i, tree in enumerate(trees):
        if not isinstance(tree, Tree):
            raise TypeError(f"trees[{i}] is a {type(tree).__name__}, not a tree built from xi, u0, I, Dx, ...")
        if str(tree) in seen:
            raise ValueError(f"trees[{seen[str(tree)]}] and trees[{i}] are the same tree, {tree}.")
        seen[str(tree)] = i
        compile_tree(tree, dim)                         # derivative axes against the grid
    if dim == 0:
        raise TypeError("Give the time axis T and at least one spatial axis.")
    if not isinstance(noise, (WhiteNoise, KPZNoise, LatticeNoise, type(None))):
        raise TypeError(f"noise must be WhiteNoise, KPZNoise, LatticeNoise or None, not {type(noise).__name__}.")
    if not isinstance(solver, (NORS, Stabilised, HopfCole)):
        raise TypeError(f"solver must be NORS(), Stabilised(substeps) or HopfCole(substeps), "
                        f"not {type(solver).__name__}.")
    if isinstance(noise, KPZNoise) and dim != 1:
        raise ValueError(f"KPZNoise is defined in 1D only. On a {dim}D grid use "
                         f"{'WhiteNoise or ' if dim == 2 else ''}LatticeNoise.")
    if isinstance(noise, WhiteNoise):
        if dim > 2:
            raise ValueError(f"WhiteNoise is defined in 1D and 2D. On a {dim}D grid use LatticeNoise.")
        if dim == 1 and not isinstance(noise.truncation, int):
            raise ValueError("In 1D the truncation is one integer J (J + 1 modes).")
    if noise is None and dim > 2:
        raise ValueError(f"A {dim}D grid needs noise=LatticeNoise().")
    if isinstance(solver, HopfCole) and (dim != 1 or noise is None):
        raise ValueError("HopfCole needs a 1D grid and a noise law.")
    if dim > 1 and (boundary != "P" or ic_boundary not in (None, "P")):
        raise ValueError(f"A {dim}D grid is periodic: boundary and ic_boundary are 1D options.")
    if isinstance(noise, LatticeNoise):
        if boundary != "P" or ic_boundary not in (None, "P"):
            raise ValueError("LatticeNoise needs a periodic grid (boundary='P').")
        if any(has_derivative(tree) for tree in trees):
            raise ValueError("LatticeNoise grids have no derivative stencil: remove Dx, Dy and Dz from the trees.")
    if not isinstance(solver, NORS) and ic_boundary not in (None, boundary):
        raise ValueError("Stabilised and HopfCole use one boundary condition: drop ic_boundary.")
    if stencil not in (None, "backward", "centred"):
        raise ValueError(f"stencil must be None, 'backward' or 'centred', not {stencil!r}.")
