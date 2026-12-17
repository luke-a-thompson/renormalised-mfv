"""The schemes of from_grid: discrete heat operators and the noise laws of the data generators.

Each builder serves both solvers. "nors" keeps the steps of the published NORS runs: one implicit step with right
sources in 1D, the explicit nine-point step in 2D. "stabilised" (and "hopf-cole") follows the solver of the data:
``substeps`` implicit steps between two stored times, with products read at the previous time (left sources).
The lattice scheme is always of the second kind.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Callable, Sequence

import numpy as np
import torch
from scipy import integrate
from torch import Tensor

from ..bphz.scheme import FourierStep, Operator, Scheme, silent_slice


# ---------------------------------------------------------------------------------------------------- noise laws
def sincos_basis(grid: Any, modes: int, length: float, *, mollified: bool = False) -> np.ndarray:
    """[modes, points]: the periodic basis [1, cos_1, sin_1, cos_2, ...] of NoiseND.WN_space_time in
    FNO-is-already-clean's data_gen, or with the mollifier weights of WN_space_time_KPZ. Kept identical to the
    generator so that the features match the generated data."""
    grid = np.asarray(grid, dtype=np.float64)
    harmonic = (np.arange(modes) + 1) // 2
    angle = 2.0 * np.pi * harmonic[:, None] * (grid - grid[0]) / length
    basis = np.sqrt(2.0 / length) * np.where(np.arange(modes)[:, None] % 2 == 1, np.cos(angle), np.sin(angle))
    basis[0] = 1.0 / np.sqrt(length)
    if mollified:
        basis = basis * np.array([_mollifier(j / modes) for j in harmonic])[:, None]
    return basis


@lru_cache(maxsize=None)
def _mollifier_radius() -> float:
    total, _ = integrate.quad(lambda u: np.exp(2.0 - 2.0 / (1.0 - u**2)), -0.9999, 0.9999)
    return 1.0 / total


def _mollifier(x: float) -> float:
    ratio = abs(x) / _mollifier_radius()
    return 0.0 if ratio >= 1 else float(np.exp(1.0 - 1.0 / (1.0 - ratio**2)))


def _rate_variance(times: int, dt: float, scale: float, source: str) -> Tensor:
    """[T]: the variance scale² / dt of the rates scale (W_n − W_{n−1}) / dt, zero on the silent slice."""
    variance = torch.full((times,), scale ** 2 / dt, dtype=torch.float64)
    variance[silent_slice(source, times)] = 0.0
    return variance


# ---------------------------------------------------------------------------------------------------- operators
def ring_derivative(values: Tensor, *, axis: int, dim: int, spacing: float, centred: bool) -> Tensor:
    """Backward or centred difference along spatial axis ``axis`` of ``dim`` on a ring of distinct points."""
    at = values.ndim - dim + axis
    previous = torch.roll(values, 1, at)
    if centred:
        return (torch.roll(values, -1, at) - previous) / (2 * spacing)
    return (values - previous) / spacing


def closed_derivative(values: Tensor, *, spacing: float, centred: bool) -> Tensor:
    """The NORS stencil of a 1D grid that stores both endpoints ("dirichlet", "neumann"): the difference of
    ``ring_derivative`` on all points but the last, which takes the value of the first."""
    if values.shape[-1] < 3:
        raise ValueError("The derivative stencil needs at least three points.")
    inner = ring_derivative(values[..., :-1], axis=0, dim=1, spacing=spacing, centred=centred)
    return torch.cat((inner, inner[..., :1]), dim=-1)


def implicit_matrix_1d(points: int, dt: float, dx: float, eps: float, boundary: str, dtype: torch.dtype) -> Tensor:
    """(1 − eps dt Δ)⁻¹ for the three-point Laplacian on a grid that stores both endpoints, with a "dirichlet"
    or "neumann" boundary."""
    laplacian = torch.diag(-2 * torch.ones(points, dtype=dtype))
    laplacian += torch.diag(torch.ones(points - 1, dtype=dtype), diagonal=1)
    laplacian += torch.diag(torch.ones(points - 1, dtype=dtype), diagonal=-1)
    if boundary == "dirichlet":
        laplacian[0, 0], laplacian[0, 1], laplacian[1, 0] = 0, 0, 0
        laplacian[-1, -1], laplacian[-1, -2], laplacian[-2, -1] = 0, 0, 0
    elif boundary == "neumann":
        laplacian[0, 1], laplacian[-1, -2] = 2, 2
    else:
        raise ValueError(f"Expected a 'dirichlet' or 'neumann' boundary, not {boundary!r}.")
    return torch.linalg.inv(torch.eye(points, dtype=dtype) - eps * dt * laplacian / dx**2)


class MatrixStep:
    """Apply a fixed 1D propagator, transferring it once per device."""

    def __init__(self, matrix: Tensor) -> None:
        self.matrix = matrix.T
        self._by_device: dict = {}

    def __call__(self, u: Tensor) -> Tensor:
        if u.device not in self._by_device:
            self._by_device[u.device] = self.matrix.to(u.device)
        return u @ self._by_device[u.device]


def _frame_step(substeps: int, power: Callable[[int], Tensor],
                operator: Callable[[Tensor], Operator]) -> dict[str, Any]:
    """k = ``substeps`` implicit steps M with the source f held fixed: out -> M^k out + dt mean(M, ..., M^k) f.

    For noise this is the mean of the k-step solution given the increment of the frame. ``power(j)`` is M^j.
    Returns the ``step`` and ``inject`` arguments of Scheme."""
    powers = [power(j) for j in range(1, substeps + 1)]
    inject = {} if substeps == 1 else {"inject": operator(sum(powers[1:], powers[0]) / substeps)}
    return {"step": operator(powers[-1]), **inject}


def _periodic_frame_step(shape: Sequence[int], spacing: Sequence[float], dt: float, eps: float,
                         substeps: int) -> dict[str, Any]:
    """_frame_step on a ring of distinct points in any dimension."""
    laplacian: Any = 0.
    for axis, (size, dx) in enumerate(zip(shape, spacing)):
        k = torch.fft.fftfreq(size, dtype=torch.float64)
        eigenvalues = 4. * torch.sin(torch.pi * k).square() / dx**2
        laplacian = laplacian + eigenvalues.reshape((size,) + (1,) * (len(shape) - axis - 1))
    return _frame_step(substeps, lambda j: (1.0 / (1.0 + eps * (dt / substeps) * laplacian)) ** j, FourierStep)


def _steps(solver: str, substeps: int | None) -> int:
    """Implicit steps per stored time: one for "nors", ``substeps`` for the other solvers."""
    if solver == "nors":
        return 1
    if type(substeps) is not int or substeps < 1:
        raise ValueError(f"solver={solver!r} needs substeps, a positive integer, not {substeps!r}.")
    return substeps


def _axes(*grids: Any, dtype: torch.dtype) -> tuple[list[Tensor], list[float]]:
    flat = [torch.asarray(grid, dtype=dtype, copy=True).flatten() for grid in grids]
    return flat, [float(grid[1] - grid[0]) for grid in flat]


# ---------------------------------------------------------------------------------------------------- schemes
def _periods(period: Any, grids: Sequence[Tensor], spacing: Sequence[float], ring: bool) -> tuple[float, ...]:
    """The period of the noise along each axis: by default that of the grid, points × spacing on a ring and the
    extent of a grid that stores both endpoints."""
    if period is None:
        return tuple(len(g) * dx if ring else float(g[-1] - g[0]) for g, dx in zip(grids, spacing))
    periods = (float(period),) * len(grids) if isinstance(period, (int, float)) else tuple(map(float, period))
    if len(periods) != len(grids):
        raise ValueError("Expected one period, or one per spatial axis.")
    return periods


def scheme_1d(T: Any, X: Any, *, noise: str | None, truncation: int | None = None, period: float | None = None,
              scale: float, solver: str, substeps: int | None = None, boundary: str = "periodic",
              stencil: str | None = None, eps: float = 1.0, dtype: torch.dtype = torch.float64) -> Scheme:
    """Implicit heat steps in 1D. A "periodic" X holds the distinct points of a ring; a "dirichlet" or "neumann"
    X stores both endpoints.

    ``noise`` "white" or "kpz": truncation + 1 sin/cos modes of period ``period`` (by default that of the grid);
    None: no noise law. ``stencil``: "backward" (also None) or "centred"."""
    (T, X), (dt, dx) = _axes(T, X, dtype=dtype)
    source, steps, centred = "right_in" if solver == "nors" else "left", _steps(solver, substeps), stencil == "centred"
    ring = boundary == "periodic"
    if ring:
        heat = _periodic_frame_step((len(X),), (dx,), dt, eps, steps)
    else:
        small = implicit_matrix_1d(len(X), dt / steps, dx, eps, boundary, dtype)
        heat = _frame_step(steps, lambda j: small if j == 1 else torch.linalg.matrix_power(small, j), MatrixStep)

    def derivative(f: Tensor, axis: int) -> Tensor:
        if ring:
            return ring_derivative(f, axis=0, dim=1, spacing=dx, centred=centred)
        return closed_derivative(f, spacing=dx, centred=centred)
    law: dict[str, Any] = {}
    if noise is not None:
        if truncation is None:
            raise ValueError(f"noise={noise!r} needs truncation.")
        (length,) = _periods(period, [X], [dx], ring)
        law = {"basis": [sincos_basis(X.numpy(), truncation + 1, length, mollified=noise == "kpz")],
               "variance": _rate_variance(len(T), dt, scale, source)}
    return Scheme(times=len(T), dt=dt, shape=(len(X),), source=source, derivative=derivative, **heat, **law)


def scheme_2d(T: Any, X: Any, Y: Any, *, noise: str | None, truncation: int | tuple[int, int] | None = None,
              period: float | tuple[float, float] | None = None, scale: float, solver: str,
              substeps: int | None = None, stencil: str | None = None, eps: float = 1.0,
              dtype: torch.dtype = torch.float64) -> Scheme:
    """A heat step on the ring of the stored points of X and Y: for "nors" the explicit nine-point step with
    right sources, otherwise ``substeps`` implicit steps.

    ``noise`` "white": ``truncation`` sin/cos modes per axis (an int or a pair) of period ``period`` (one, or one
    per axis; by default that of the grid); None: no noise law. ``stencil``: "centred" (also None) or "backward"."""
    (T, X, Y), (dt, dx, dy) = _axes(T, X, Y, dtype=dtype)
    source = "right_out" if solver == "nors" else "left"
    law: dict[str, Any] = {}
    if noise is not None:
        if truncation is None:
            raise ValueError(f"noise={noise!r} needs truncation.")
        counts = (truncation,) * 2 if isinstance(truncation, int) else tuple(truncation)
        if len(counts) != 2:
            raise ValueError("Expected one noise truncation, or one per spatial axis.")
        lengths = _periods(period, [X, Y], [dx, dy], True)
        law = {"basis": [sincos_basis(g.numpy(), n, length) for g, n, length in zip((X, Y), counts, lengths)],
               "variance": _rate_variance(len(T), dt, scale, source)}

    def nine_point_step(u: Tensor) -> Tensor:
        up, down = torch.roll(u, 1, -2), torch.roll(u, -1, -2)
        cross = up + down + torch.roll(u, 1, -1) + torch.roll(u, -1, -1)
        diagonal = torch.roll(up, 1, -1) + torch.roll(up, -1, -1) + torch.roll(down, 1, -1) + torch.roll(down, -1, -1)
        return u + eps * dt / dx ** 2 * (0.5 * cross + 0.25 * diagonal - 3.0 * u)

    operators: dict[str, Any] = {"step": nine_point_step}
    if solver != "nors":
        operators = _periodic_frame_step((len(X), len(Y)), (dx, dy), dt, eps, _steps(solver, substeps))
    return Scheme(
        times=len(T), dt=dt, shape=(len(X), len(Y)), source=source, **operators, **law,
        derivative=lambda f, axis: ring_derivative(f, axis=axis, dim=2, spacing=(dx, dy)[axis],
                                                   centred=stencil != "backward"))


def scheme_lattice(T: Any, axes: Sequence[Any], *, scale: float, substeps: int = 1, eps: float = 1.0) -> Scheme:
    """``substeps`` periodic implicit steps with left sources and one independent noise value per cell, in any
    dimension. Each axis holds the distinct lattice points, without a duplicated endpoint. The rate variance is
    scale² / (dt × cell volume)."""
    shape, spacing = tuple(len(np.ravel(axis)) for axis in axes), tuple(_uniform_spacing(axis) for axis in axes)
    times, dt = len(np.ravel(T)), _uniform_spacing(T)
    if min(shape) < 2:
        raise ValueError("A lattice needs at least two points per axis.")
    return Scheme(times=times, dt=dt, shape=shape, source="left",
                  **_periodic_frame_step(shape, spacing, dt, eps, substeps),
                  spectrum=torch.ones(shape, dtype=torch.float64),
                  variance=_rate_variance(times, dt, scale, "left") / math.prod(spacing))


def _uniform_spacing(axis: Any) -> float:
    delta = np.diff(np.asarray(axis, dtype=np.float64).ravel())
    if not len(delta) or delta[0] <= 0 or not np.allclose(delta, delta[0], rtol=1e-6, atol=0):
        raise ValueError("Expected a uniformly increasing lattice grid.")
    return float(delta.mean())
