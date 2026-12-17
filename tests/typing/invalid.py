"""Every line marked E must be a type error."""
import numpy as np

from renormalised_mfv import Dx, HopfCole, I, KPZNoise, WhiteNoise, from_grid, u0, xi

psi = I(xi)
T = X = Y = Z = np.linspace(0, 1, 9)

xi * xi  # E
xi**2  # E
Dx(xi)  # E
Dx(psi**2)  # E
Dx(xi * psi)  # E
(xi * psi) * xi  # E
xi * (xi * psi)  # E
I(3)  # E
from_grid([psi], T, X, Y, noise=KPZNoise(8), scale=1.0)  # E
from_grid([psi], T, X, Y, noise=WhiteNoise(8), scale=1.0, solver=HopfCole(5))  # E
from_grid([psi], T, X, Y, noise=WhiteNoise(8), scale=1.0, boundary="D")  # E
from_grid([psi], T, X, Y, Z, noise=WhiteNoise(8), scale=1.0)  # E
from_grid([psi], T, X, noise=WhiteNoise(8))  # E
from_grid([psi], T, X, noise=WhiteNoise(8), scale=1.0, stencil="forward")  # E
from_grid(["I[xi]"], T, X, noise=WhiteNoise(8), scale=1.0)  # E
