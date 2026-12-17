"""The part of FNO-is-already-clean's data_gen/src/NoiseND.py that the schemes use: the periodic
sin/cos basis and its mollifier weights. Copied verbatim so that the features match the generated data."""
from __future__ import annotations

import numpy as np
from scipy import integrate


def _sincos_basis(grid: np.ndarray, n_modes: int, length: float) -> np.ndarray:
    """Periodic (real Fourier): [1, cos_1, sin_1, cos_2, ...] truncated to N modes."""
    shifted = grid - grid[0]
    basis = np.empty((n_modes, grid.size))
    for k in range(n_modes):
        if k == 0:
            basis[k] = 1.0 / np.sqrt(length)
            continue
        harmonic = (k + 1) // 2
        angle = 2.0 * np.pi * harmonic * shifted / length
        basis[k] = np.sqrt(2.0 / length) * (np.cos(angle) if k % 2 == 1 else np.sin(angle))
    return basis


class NoiseND:
    """The sincos, cylindrical case of NoiseND: only the basis and the mollifier."""

    def __init__(self, basis="sincos", covariance="cylindrical"):
        if basis != "sincos" or covariance != "cylindrical":
            raise ValueError("Only basis='sincos' with covariance='cylindrical' is provided here.")
        self.basis = basis
        self.covariance = covariance
        self._basis_1d = _sincos_basis
        self._R = self._compute_R()

    def _phi_mollifier(self, x: float) -> float:
        abs_x = abs(x)
        if abs_x >= self._R:
            return 0.0
        ratio = abs_x / self._R
        return float(np.exp(1.0 - 1.0 / (1.0 - ratio**2)))

    def _mollifier_scales(self, total_modes, epsilon):
        scales = np.empty(total_modes, dtype=float)
        for i in range(total_modes):
            j = 0 if i == 0 else (i + 1) // 2
            scales[i] = self._phi_mollifier(j * epsilon)
        return scales

    @staticmethod
    def _compute_R():
        def integrand(u):
            return np.exp(2.0 - 2.0 / (1.0 - u**2))

        integral, _ = integrate.quad(integrand, -0.9999, 0.9999)
        return 1.0 / integral
