"""A linear time-stepping scheme with a Gaussian noise law: everything the renormalization needs to know.

The scheme supplies the heat integral, the spatial derivatives and the initial path as they are computed for the
features, and the law of the noise rates xi: independent time slices, slice n having covariance
variance[n] * Q with Q = B^T B for a tensor-product basis B (or Q given by its spectrum on a periodic grid).
Fourier symbols for the exact moments are read off the same operations by applying them to point sources.
"""
from __future__ import annotations

import math
from itertools import islice, product

import torch


def silent_slice(source, times):
    """The time slice of the rates that carries no increment of the cumulative noise: a left source reads the
    increment that follows its slice, so the last slice has none; a right source reads the one before it."""
    return times - 1 if source == "left" else 0


class FourierStep:
    """Periodic step defined by a real, even Fourier multiplier on the full grid."""

    def __init__(self, symbol):
        self.symbol = torch.as_tensor(symbol, dtype=torch.float64)
        self.dims = tuple(range(-self.symbol.ndim, 0))
        self._half = {}

    def __call__(self, u):
        key = u.device, u.dtype
        if key not in self._half:
            self._half[key] = self.symbol[..., :self.symbol.shape[-1] // 2 + 1].to(u)
        return torch.fft.irfftn(self._half[key] * torch.fft.rfftn(u, dim=self.dims),
                               s=self.symbol.shape, dim=self.dims)


class Scheme:
    """``step`` applies the one-step propagator to [..., *shape]. ``source`` fixes the heat integral out = I[f]:
        'right_in'   out_n = step(out_{n-1} + dt f_n)
        'right_out'  out_n = step(out_{n-1}) + dt f_n
        'left'       out_n = step(out_{n-1} + dt f_{n-1})
    with out_0 = 0. If ``inject`` is given, step(out + dt f) is step(out) + dt inject(f) instead. ``lag`` is the number of slices by which the source trails the output (1 for 'left', else
    0) and ``silent_slice`` the slice that carries no increment. ``derivative(f, axis)`` is the spatial derivative stencil. ``duplicate`` says that the last
    grid point of every axis repeats the first (a periodic grid stored with both endpoints). ``basis`` is a list
    with one [modes, points] array per axis; ``spectrum`` instead gives the eigenvalues of Q on the periodic grid.
    The optional ``noise_scale`` records the amplitude already included in ``variance`` for converting unscaled
    inputs. ``derivative_mode`` identifies the stencil for graphs that declare one.
    """

    def __init__(self, *, times, dt, shape, step, source, variance, derivative=None, initial_step=None, inject=None,
                 basis=None, spectrum=None, duplicate=False, noise_scale=None, derivative_mode=None):
        if source not in ("right_in", "right_out", "left"):
            raise ValueError("source must be 'right_in', 'right_out' or 'left'.")
        has_covariance = basis is not None or spectrum is not None
        if (basis is not None and spectrum is not None) or has_covariance != (variance is not None):
            raise ValueError("Supply variance with exactly one of basis and spectrum, or omit all three for raw evaluation.")
        self.T, self.dt, self.shape, self.dim = int(times), float(dt), tuple(shape), len(shape)
        if inject is not None and source == "right_out":
            raise ValueError("inject applies to sources added before the step.")
        self.step, self.source, self.derivative, self.inject = step, source, derivative, inject
        self.lag, self.silent_slice = int(source == "left"), silent_slice(source, self.T)
        self.initial_step = step if initial_step is None else initial_step
        self.variance = None if variance is None else torch.as_tensor(variance, dtype=torch.float64)
        self.noise_scale = None if noise_scale is None else float(noise_scale)
        self.derivative_mode = derivative_mode
        self.basis = None if basis is None else [torch.as_tensor(b, dtype=torch.float64) for b in basis]
        self.duplicate = bool(duplicate)
        self.periodic_shape = tuple(n - 1 for n in self.shape) if duplicate else self.shape
        self._spectrum = None if spectrum is None else torch.as_tensor(spectrum, dtype=torch.float64)
        self._space = tuple(range(-self.dim, 0))
        self._kernels, self._stationary, self._linear_moments = {}, None, None

    # ------------------------------------------------------------------ the operations of the features
    def advance(self, previous, source):
        """One update of an integral, given the correctly time-aligned source."""
        if self.source == "right_out":
            return self.step(previous) + self.dt * source
        if self.inject is not None:
            return self.step(previous) + self.dt * self.inject(source)
        return self.step(previous + self.dt * source)

    def integrate(self, f):
        """The heat integral of f [B, T, *shape]."""
        # Keep previous states immutable for differentiable raw feature builds.
        path = [torch.zeros_like(f[:, 0])]
        for n in range(1, self.T):
            path.append(self.advance(path[-1], f[:, n - self.lag]))
        return torch.stack(path, dim=1)

    def derive(self, f, d):
        for axis, order in enumerate(d):
            for _ in range(order):
                f = self.derivative(f, axis)
        return f

    def initial(self, u0):
        """The path [B, T, *shape] of u0 [B, *shape] under the initial propagator."""
        path = [torch.as_tensor(u0)]
        for _ in range(1, self.T):
            path.append(self.initial_step(path[-1]))
        return torch.stack(path, dim=1)

    # ------------------------------------------------------------------ the noise law in modes
    def mode_chunks(self, slices=None, max_elements=2 ** 26):
        """Batches [b, T, *shape] of deterministic inputs e with sum over all batches of e (x) e = Cov(xi).

        Each input is one basis function on one time slice. ``slices`` restricts the time slices."""
        if self.basis is None:
            raise NotImplementedError("Mode sums need the noise law as a basis.")
        modes = self._modes()
        per = max(1, max_elements // (self.T * modes[0].numel()))
        for n in (range(self.T) if slices is None else slices):
            if self.variance[n] > 0:
                for first in range(0, len(modes), per):
                    part = modes[first:first + per]
                    e = torch.zeros((len(part), self.T) + self.shape, dtype=torch.float64)
                    e[:, n] = self.variance[n].sqrt() * part
                    yield e

    def _modes(self):
        """[m, *shape] functions whose sum of e (x) e is the spatial covariance. An axis with more basis functions
        than points is replaced by the at most ``points`` principal ones of the same covariance."""
        if getattr(self, "_mode_cache", None) is None:
            modes = None
            for b in self.basis:
                if len(b) > b.shape[1]:
                    values, vectors = torch.linalg.eigh(b.T @ b)
                    keep = values > 1e-14 * values.max()
                    b = (vectors[:, keep] * values[keep].sqrt()).T
                modes = b if modes is None else \
                    torch.einsum("m...,nz->mn...z", modes, b).reshape(-1, *modes.shape[1:], b.shape[1])
            self._mode_cache = modes
        return self._mode_cache

    # ------------------------------------------------------------------ Fourier symbols for the exact moments
    def _to_periodic(self, f):
        return f[(...,) + tuple(slice(0, n) for n in self.periodic_shape)]

    def _from_periodic(self, f):
        if self.duplicate:
            for axis in self._space:
                f = torch.cat((f, f.narrow(axis, 0, 1)), dim=axis)
        return f

    def _response(self, d):
        """Response at time t to a point source at time s and the spatial origin."""
        f = torch.zeros((self.T, self.T) + self.periodic_shape, dtype=torch.float64)
        f[(torch.arange(self.T), torch.arange(self.T)) + (0,) * self.dim] = 1.0
        return self._to_periodic(self.derive(self.integrate(self._from_periodic(f)), d))

    def kernel_hat(self, d):
        """[*periodic_shape, T, T] complex: entry (t, s) is the spatial Fourier transform of the kernel of D^d I
        from a source at time s to the value at time t (valid when the scheme is stationary)."""
        d = tuple(d)
        if d not in self._kernels:
            hat = torch.fft.fftn(self._response(d), dim=self._space)
            self._kernels[d] = hat.permute(*range(2, 2 + self.dim), 1, 0).contiguous()
        return self._kernels[d]

    def covariance_hat(self):
        """[*periodic_shape, T, T]: Fourier transform of Cov(xi(t, x), xi(s, y)) in x - y."""
        return (self.spectrum[..., None, None] * torch.diag(self.variance)).to(torch.complex128)

    @property
    def spectrum(self):
        """Eigenvalues of Q on the periodic grid, or None if Q is not translation invariant there."""
        if self._spectrum is None and self.basis is not None and self._stationary is not False:
            factors = []
            for b, n in zip(self.basis, self.periodic_shape):
                if self.duplicate and not torch.allclose(b[:, 0], b[:, -1], rtol=1e-9, atol=1e-11):
                    return None
                q = (b.T @ b)[:n, :n]
                shifts = (torch.arange(n)[None, :] - torch.arange(n)[:, None]) % n
                if not torch.allclose(q, q[0][shifts], rtol=1e-9, atol=1e-11 * float(q.abs().max())):
                    return None
                factors.append(torch.fft.fft(q[0]).real)
            spectrum = factors[0]
            for factor in factors[1:]:
                spectrum = spectrum[..., None] * factor
            self._spectrum = spectrum
        return self._spectrum

    def _translation_invariant(self, operator, max_elements=2 ** 19):
        """Every column of a translation-invariant linear operator is a shift of the first."""
        n = math.prod(self.periodic_shape)
        chunk = max(1, max_elements // n)
        shifts = product(*(range(size) for size in self.periodic_shape))
        for start in range(0, n, chunk):
            count = min(chunk, n - start)
            impulses = torch.zeros((count, n), dtype=torch.float64)
            impulses.diagonal(offset=start).fill_(1)
            images = operator(self._from_periodic(impulses.reshape(-1, *self.periodic_shape)))
            if start == 0:
                origin = self._to_periodic(images[0]).clone()
                atol = 1e-12 * float(origin.abs().max())
            expected = torch.stack([torch.roll(origin, shift, self._space) for shift in islice(shifts, count)])
            if not torch.allclose(images, self._from_periodic(expected), rtol=1e-9, atol=atol):
                return False
        return True

    @property
    def stationary(self):
        """Whether the noise and each spatial operator are translation invariant."""
        if self._stationary is None:
            ok = self.spectrum is not None and all(
                isinstance(operator, FourierStep) or self._translation_invariant(operator)
                for operator in (self.step, self.inject) if operator is not None)
            if ok and self.derivative is not None:
                for axis in range(self.dim):
                    if not self._translation_invariant(
                            lambda f: self.derivative(f[:, None], axis)[:, 0]):
                        ok = False
                        break
            self._stationary = bool(ok)
        return self._stationary
