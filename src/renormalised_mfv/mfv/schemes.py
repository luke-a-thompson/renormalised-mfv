"""The schemes of from_grid: discrete heat operators and the noise laws of the data generators.

Each builder serves both solvers. "nors" keeps the steps of the published NORS runs: one implicit step with right
sources in 1D, the explicit nine-point step in 2D. "stabilised" (and "hopf-cole") follows the solver of the data:
``substeps`` implicit steps between two stored times, with products read at the previous time (left sources).
The lattice scheme is always of the second kind.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from scipy import integrate

from ..bphz.scheme import FourierStep, Scheme, silent_slice


# ---------------------------------------------------------------------------------------------------- noise laws
def sincos_basis(grid, modes, length, *, mollified=False):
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
def _mollifier_radius():
    total, _ = integrate.quad(lambda u: np.exp(2.0 - 2.0 / (1.0 - u**2)), -0.9999, 0.9999)
    return 1.0 / total


def _mollifier(x):
    ratio = abs(x) / _mollifier_radius()
    return 0.0 if ratio >= 1 else float(np.exp(1.0 - 1.0 / (1.0 - ratio**2)))


def _rate_variance(times, dt, scale, source):
    """[T]: the variance scale² / dt of the rates scale (W_n − W_{n−1}) / dt, zero on the silent slice."""
    variance = torch.full((times,), scale ** 2 / dt, dtype=torch.float64)
    variance[silent_slice(source, times)] = 0.0
    return variance


# ---------------------------------------------------------------------------------------------------- operators
def endpoint_derivative(values, *, axis, dim, spacing, centred):
    """Backward or centred difference along spatial axis ``axis`` of ``dim``, on a periodic grid that stores both
    endpoints."""
    at = values.ndim - dim + axis
    if values.shape[at] < 3:
        raise ValueError("The derivative stencil needs at least three points per axis.")
    core = values.narrow(at, 0, values.shape[at] - 1)
    previous = torch.roll(core, 1, at)
    if centred:
        derivative = (torch.roll(core, -1, at) - previous) / (2 * spacing)
    else:
        derivative = (core - previous) / spacing
    return torch.cat((derivative, derivative.narrow(at, 0, 1)), at)


def implicit_matrix_1d(points, dt, dx, eps, boundary, dtype):
    """(1 − eps dt Δ)⁻¹ for the three-point Laplacian with a "periodic", "dirichlet" or "neumann" boundary."""
    laplacian = torch.diag(-2 * torch.ones(points, dtype=dtype))
    laplacian += torch.diag(torch.ones(points - 1, dtype=dtype), diagonal=1)
    laplacian += torch.diag(torch.ones(points - 1, dtype=dtype), diagonal=-1)
    if boundary == "dirichlet":
        laplacian[0, 0], laplacian[0, 1], laplacian[1, 0] = 0, 0, 0
        laplacian[-1, -1], laplacian[-1, -2], laplacian[-2, -1] = 0, 0, 0
    elif boundary == "neumann":
        laplacian[0, 1], laplacian[-1, -2] = 2, 2
    elif boundary == "periodic":
        laplacian[-1, 1], laplacian[0, -2] = 1, 1
    else:
        raise ValueError(f"Unknown boundary condition: {boundary}")
    return torch.linalg.inv(torch.eye(points, dtype=dtype) - eps * dt * laplacian / dx**2)


class MatrixStep:
    """Apply a fixed 1D propagator, transferring it once per device."""

    def __init__(self, matrix):
        self.matrix = matrix.T
        self._by_device = {}

    def __call__(self, u):
        if u.device not in self._by_device:
            self._by_device[u.device] = self.matrix.to(u.device)
        return u @ self._by_device[u.device]


def _frame_step(substeps, power, operator):
    """k = ``substeps`` implicit steps M with the source f held fixed: out -> M^k out + dt mean(M, ..., M^k) f.

    For noise this is the mean of the k-step solution given the increment of the frame. ``power(j)`` is M^j.
    Returns the ``step`` and ``inject`` arguments of Scheme."""
    powers = [power(j) for j in range(1, substeps + 1)]
    inject = {} if substeps == 1 else {"inject": operator(sum(powers) / substeps)}
    return {"step": operator(powers[-1]), **inject}


def _periodic_frame_step(shape, spacing, dt, eps, substeps):
    """_frame_step on the distinct points of a periodic grid in any dimension."""
    laplacian = 0.
    for axis, (size, dx) in enumerate(zip(shape, spacing)):
        k = torch.fft.fftfreq(size, dtype=torch.float64)
        eigenvalues = 4. * torch.sin(torch.pi * k).square() / dx**2
        laplacian = laplacian + eigenvalues.reshape((size,) + (1,) * (len(shape) - axis - 1))
    return _frame_step(substeps, lambda j: (1.0 / (1.0 + eps * (dt / substeps) * laplacian)) ** j, FourierStep)


def _axes(*grids, dtype):
    grids = [torch.asarray(grid, dtype=dtype, copy=True).flatten() for grid in grids]
    return grids, [float(grid[1] - grid[0]) for grid in grids]


# ---------------------------------------------------------------------------------------------------- schemes
def scheme_1d(T, X, *, noise, truncation=None, domain=None, scale, solver, substeps=None, boundary="periodic",
              ic_boundary=None, stencil=None, eps=1.0, dtype=torch.float64):
    """The implicit heat step on a grid that stores both endpoints, with boundary condition ``boundary`` (and
    ``ic_boundary`` for the heat flow of the initial condition, "nors" only).

    ``noise`` "white" or "kpz": truncation + 1 sin/cos modes on a domain of length ``domain`` (by default the
    extent of X); None: no noise law. ``stencil``: "backward" (also None) or "centred"."""
    (T, X), (dt, dx) = _axes(T, X, dtype=dtype)
    source, steps = ("right_in", 1) if solver == "nors" else ("left", substeps)

    def operators(condition):
        small = implicit_matrix_1d(len(X), dt / steps, dx, eps, condition, dtype)
        return _frame_step(steps, lambda j: small if j == 1 else torch.linalg.matrix_power(small, j), MatrixStep)

    heat = operators(boundary)
    initial = heat["step"] if ic_boundary in (None, boundary) else operators(ic_boundary)["step"]
    law = {}
    if noise is not None:
        length = float(X[-1] - X[0]) if domain is None else float(domain)
        law = {"basis": [sincos_basis(X.numpy(), truncation + 1, length, mollified=noise == "kpz")],
               "variance": _rate_variance(len(T), dt, scale, source)}
    return Scheme(
        times=len(T), dt=dt, shape=(len(X),), source=source, duplicate=boundary == "periodic",
        initial_step=initial, **heat, **law,
        derivative=lambda f, axis: endpoint_derivative(f, axis=0, dim=1, spacing=dx, centred=stencil == "centred"))


def scheme_2d(T, X, Y, *, noise, truncation=None, domain=None, scale, solver, substeps=None, stencil=None, eps=1.0,
              dtype=torch.float64):
    """A periodic heat step over all stored points: for "nors" the explicit nine-point step with right sources,
    otherwise ``substeps`` implicit steps.

    ``noise`` "white": ``truncation`` sin/cos modes per axis (an int or a pair) on a domain of lengths ``domain``
    (by default the extents of X and Y); None: no noise law. ``stencil``: None for the centred difference on
    distinct periodic points, "backward" or "centred" for the stencils of grids that store both endpoints."""
    (T, X, Y), (dt, dx, dy) = _axes(T, X, Y, dtype=dtype)
    source = "right_out" if solver == "nors" else "left"
    law = {}
    if noise is not None:
        counts = (truncation,) * 2 if np.isscalar(truncation) else tuple(truncation)
        lengths = (float(X[-1] - X[0]), float(Y[-1] - Y[0])) if domain is None else \
            (domain,) * 2 if np.isscalar(domain) else tuple(domain)
        if len(counts) != 2 or len(lengths) != 2:
            raise ValueError("Expected one noise truncation and domain length per spatial axis.")
        law = {"basis": [sincos_basis(g.numpy(), n, length) for g, n, length in zip((X, Y), counts, lengths)],
               "variance": _rate_variance(len(T), dt, scale, source)}

    def nine_point_step(u):
        up, down = torch.roll(u, 1, -2), torch.roll(u, -1, -2)
        cross = up + down + torch.roll(u, 1, -1) + torch.roll(u, -1, -1)
        diagonal = torch.roll(up, 1, -1) + torch.roll(up, -1, -1) + torch.roll(down, 1, -1) + torch.roll(down, -1, -1)
        return u + eps * dt / dx ** 2 * (0.5 * cross + 0.25 * diagonal - 3.0 * u)

    if solver == "nors":
        operators = {"step": nine_point_step}
    else:
        operators = _periodic_frame_step((len(X), len(Y)), (dx, dy), dt, eps, substeps)

    def derivative(f, axis):
        spacing = (dx, dy)[axis]
        if stencil is None:
            return (torch.roll(f, -1, axis - 2) - torch.roll(f, 1, axis - 2)) / (2.0 * spacing)
        return endpoint_derivative(f, axis=axis, dim=2, spacing=spacing, centred=stencil == "centred")

    return Scheme(times=len(T), dt=dt, shape=(len(X), len(Y)), source=source, derivative=derivative,
                  **operators, **law)


def scheme_lattice(T, axes, *, scale, substeps=1, eps=1.0):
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


def _uniform_spacing(axis):
    delta = np.diff(np.asarray(axis, dtype=np.float64).ravel())
    if not len(delta) or delta[0] <= 0 or not np.allclose(delta, delta[0], rtol=1e-6, atol=0):
        raise ValueError("Expected a uniformly increasing lattice grid.")
    return float(delta.mean())
