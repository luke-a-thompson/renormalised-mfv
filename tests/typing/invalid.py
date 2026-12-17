"""Every line marked E must be a type error."""
import numpy as np

from renormalised_mfv import Dx, I, from_grid, u0, xi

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
from_grid([psi], T, X, Y, noise="kpz", truncation=8, scale=1.0)  # E
from_grid([psi], T, X, Y, noise="white", truncation=8, scale=1.0, boundary="dirichlet")  # E
from_grid([psi], T, X, Y, Z, noise="white", truncation=8, scale=1.0)  # E
from_grid([psi], T, X, noise="white", scale=1.0)  # E
from_grid([psi], T, X, noise="white", truncation=(4, 4), scale=1.0)  # E
from_grid([psi], T, X, noise="lattice", truncation=4, scale=1.0)  # E
from_grid([psi], T, X, noise="gaussian", scale=1.0)  # E
from_grid([psi], T, X, noise="white", truncation=8)  # E
from_grid([psi], T, X, noise=None, scale=1.0, solver="implicit")  # E
from_grid([psi], T, X, noise=None, scale=1.0, boundary="D")  # E
from_grid([psi], T, X, noise=None, scale=1.0, derivative="forward")  # E
from_grid(["I[xi]"], T, X, noise=None, scale=1.0)  # E
