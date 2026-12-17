"""Discrete heat operators and generator noise laws for model feature vectors.

With ``substeps`` every scheme is the same: implicit steps as many as the solver took per frame, products read at the
previous frame (left sources). Without it, scheme_1d and scheme_2d keep the steps of the published NORS runs.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .noise import NoiseND
from ..bphz import Scheme
from ..bphz.scheme import FourierStep, silent_slice


def endpoint_derivative(values, *, axis, spatial_dimension, spacing, mode=1):
    """Periodic endpoint stencil, with backward/centered selection."""
    dimension = values.ndim - spatial_dimension + axis - 1
    if axis not in range(1, spatial_dimension + 1) or values.shape[dimension] < 3:
        raise ValueError("Invalid endpoint-periodic derivative axis or grid.")
    core = values.narrow(dimension, 0, values.shape[dimension] - 1)
    previous = torch.roll(core, 1, dimension)
    if mode is True or mode == 1:
        derivative = (core - previous) / spacing
    elif mode == 2:
        derivative = (torch.roll(core, -1, dimension) - previous) / (2 * spacing)
    else:
        raise ValueError("Derivative mode must be True/1 (backward) or 2 (centered).")
    return torch.cat((derivative, derivative.narrow(dimension, 0, 1)), dimension)


def parabolic_matrix_1d(n_points: int, dt: float, dx: float, eps: float, bc: str, *, device=None, dtype=None):
    kwargs = {"device": device, "dtype": dtype}
    n = n_points - 1
    mat = torch.diag(-2 * torch.ones(n + 1, **kwargs))
    mat += torch.diag(torch.ones(n, **kwargs), diagonal=1)
    mat += torch.diag(torch.ones(n, **kwargs), diagonal=-1)
    if bc == "D":
        mat[0, 0], mat[0, 1], mat[1, 0] = 0, 0, 0
        mat[-1, -1], mat[-1, -2], mat[-2, -1] = 0, 0, 0
    elif bc == "N":
        mat[0, 1], mat[-1, -2] = 2, 2
    elif bc == "P":
        mat[-1, 1], mat[0, -2] = 1, 1
    else:
        raise ValueError(f"Unknown boundary condition: {bc}")
    eye = torch.eye(n + 1, **kwargs)
    return torch.linalg.inv(eye - eps * dt * mat / (dx**2))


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
    Returns Scheme arguments."""
    if type(substeps) is not int or substeps < 1:
        raise ValueError("substeps must be a positive integer.")
    powers = [power(j) for j in range(1, substeps + 1)]
    inject = {} if substeps == 1 else {"inject": operator(sum(powers) / substeps)}
    return {"step": operator(powers[-1]), **inject}


def implicit_heat_steps(shape, spacing, dt, *, eps=1.0, substeps=1):
    """_frame_step on the distinct points of a periodic grid in any dimension."""
    laplacian = 0.
    for axis, (size, dx) in enumerate(zip(shape, spacing)):
        k = torch.fft.fftfreq(size, dtype=torch.float64)
        eigenvalues = 4. * torch.sin(torch.pi * k).square() / dx**2
        laplacian = laplacian + eigenvalues.reshape((size,) + (1,) * (len(shape) - axis - 1))
    return _frame_step(substeps, lambda j: (1.0 / (1.0 + eps * (dt / substeps) * laplacian)) ** j, FourierStep)


def sincos_basis(grid, modes, length, *, mollified=False):
    """[modes, points]: the basis of NoiseND.WN_space_time, or with the weights of WN_space_time_KPZ."""
    noise = NoiseND(basis="sincos", covariance="cylindrical")
    basis = np.asarray(noise._basis_1d(np.asarray(grid, dtype=np.float64), int(modes), float(length)))
    if mollified:
        basis = basis * noise._mollifier_scales(int(modes), 1.0 / int(modes))[:, None]
    return basis


def _rate_variance(times, dt, noise_scale, source):
    variance = torch.full((times,), noise_scale ** 2 / dt, dtype=torch.float64)
    variance[silent_slice(source, times)] = 0.0
    return variance


def scheme_1d(T, X, *, noise_truncation, noise_law="kpz", noise_scale=0.1, eps=1.0, bc="P", ic_bc="P",
              derivative_mode=2, noise_domain_length=None, substeps=None, dtype=torch.float64):
    """Implicit heat step with the noise of NoiseND.WN_space_time_KPZ ('kpz') or WN_space_time ('white'):
    xi_n = noise_scale (W_n - W_{n-1}) / dt with J + 1 sincos modes, J = noise_truncation."""
    if noise_truncation is not None and noise_law not in ("kpz", "white"):
        raise ValueError("noise_law must be 'kpz' or 'white'.")
    T, X = (torch.asarray(grid, dtype=dtype, copy=True).flatten() for grid in (T, X))
    dt, dx, source = float(T[1] - T[0]), float(X[1] - X[0]), "right_in" if substeps is None else "left"
    k = 1 if substeps is None else substeps

    def operators(boundary):
        small = parabolic_matrix_1d(len(X), dt / k, dx, eps, boundary, dtype=dtype)
        return _frame_step(k, lambda j: small if j == 1 else torch.linalg.matrix_power(small, j), MatrixStep)

    heat = operators(bc)
    initial = heat["step"] if ic_bc == bc else operators(ic_bc)["step"]
    basis = variance = None
    if noise_truncation is not None:
        length = float(X[-1] - X[0]) if noise_domain_length is None else float(noise_domain_length)
        basis = [sincos_basis(X.numpy(), int(noise_truncation) + 1, length, mollified=noise_law == "kpz")]
        variance = _rate_variance(len(T), dt, noise_scale, source)
    return Scheme(
        times=len(T), dt=dt, shape=(len(X),), source=source, duplicate=bc == "P",
        noise_scale=noise_scale, derivative_mode=derivative_mode or 1,
        initial_step=initial, **heat,
        derivative=lambda f, axis: endpoint_derivative(f, axis=1, spatial_dimension=1, spacing=dx,
                                                       mode=derivative_mode or 1),
        basis=basis, variance=variance)


def scheme_2d(T, X, Y, *, noise_truncation, noise_scale=0.1, eps=1.0, derivative_mode=0, noise_domain_lengths=None,
              substeps=None, dtype=torch.float64):
    """Periodic step over all stored points, with the noise of NoiseND.WN_space_time: rates
    noise_scale (W_n - W_{n-1}) / dt, ``noise_truncation`` sincos modes per axis.

    Without ``substeps``: the explicit nine-point step with right sources of the published runs."""
    T, X, Y = (torch.asarray(g, dtype=dtype, copy=True).flatten() for g in (T, X, Y))
    dt, dx, dy = float(T[1] - T[0]), float(X[1] - X[0]), float(Y[1] - Y[0])
    source = "right_out" if substeps is None else "left"
    basis = variance = None
    if noise_truncation is not None:
        counts = (noise_truncation,) * 2 if np.isscalar(noise_truncation) else tuple(noise_truncation)
        lengths = noise_domain_lengths
        if lengths is None:
            lengths = (float(X[-1] - X[0]), float(Y[-1] - Y[0]))
        if len(counts) != 2 or len(lengths) != 2:
            raise ValueError("Expected one noise truncation and domain length per spatial axis.")
        basis = [sincos_basis(g.numpy(), n, length) for g, n, length in zip((X, Y), counts, lengths)]
        variance = _rate_variance(len(T), dt, noise_scale, source)

    def step(u):
        up, down = torch.roll(u, 1, -2), torch.roll(u, -1, -2)
        cross = up + down + torch.roll(u, 1, -1) + torch.roll(u, -1, -1)
        diagonal = torch.roll(up, 1, -1) + torch.roll(up, -1, -1) + torch.roll(down, 1, -1) + torch.roll(down, -1, -1)
        return u + eps * dt / dx ** 2 * (0.5 * cross + 0.25 * diagonal - 3.0 * u)

    operators = {"step": step}
    if substeps is not None:
        operators = implicit_heat_steps((len(X), len(Y)), (dx, dy), dt, eps=eps, substeps=substeps)

    def derivative(f, axis):
        spacing = dx if axis == 0 else dy
        if derivative_mode:
            return endpoint_derivative(f, axis=axis + 1, spatial_dimension=2, spacing=spacing, mode=derivative_mode)
        return (torch.roll(f, -1, axis - 2) - torch.roll(f, 1, axis - 2)) / (2.0 * spacing)

    return Scheme(
        times=len(T), dt=dt, shape=(len(X), len(Y)), source=source, derivative=derivative, **operators,
        noise_scale=noise_scale, derivative_mode=derivative_mode,
        basis=basis, variance=variance)


def scheme_lattice(shape, spacing, dt, steps, *, sigma=1.0, eps=1.0, substeps=1):
    """Periodic implicit_heat_steps with left sources and independent noise per cell.

    Each axis contains the distinct lattice points, without a duplicated endpoint.
    The rate variance is sigma² / (dt * cell volume).
    """
    shape, spacing = tuple(shape), tuple(spacing)
    if not shape or len(shape) != len(spacing) or min(shape) < 2 or min(spacing) <= 0 or dt <= 0:
        raise ValueError("Expected a positive time step and a positive spacing per lattice axis.")
    operators = implicit_heat_steps(shape, spacing, dt, eps=eps, substeps=substeps)
    variance = _rate_variance(steps + 1, dt, sigma, "left") / math.prod(spacing)
    return Scheme(times=steps + 1, dt=dt, shape=shape, source="left", noise_scale=sigma, **operators,
                  derivative_mode=0, spectrum=torch.ones(shape, dtype=torch.float64), variance=variance)


def _uniform_spacing(axis):
    delta = np.diff(np.asarray(axis, dtype=np.float64).ravel())
    if not len(delta) or delta[0] <= 0 or not np.allclose(delta, delta[0], rtol=1e-6, atol=0):
        raise ValueError("Expected a uniformly increasing lattice grid.")
    return float(delta.mean())
