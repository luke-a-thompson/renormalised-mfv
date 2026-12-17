"""Must type-check without errors."""
import numpy as np

from renormalised_mfv import Dx, Dy, Features, Field, I, Tree, from_grid, u0, xi
from renormalised_mfv.symbols import Convolved, NoisyProduct, Product

psi: Convolved = I(xi)
square: Product = psi**2
noisy: NoisyProduct = xi * psi
noisy_right: NoisyProduct = psi * xi
noisy_more: NoisyProduct = (xi * psi) * u0
grad: Convolved = Dx(psi)
grad_u0: Field = Dx(u0)
mixed: Convolved = Dy(Dx(I(psi**2)))
trees: list[Tree] = [psi, square, I(square), noisy, I(noisy), Dx(psi) * Dx(u0), I(grad**2), u0]

T = X = Y = Z = np.linspace(0, 1, 9)
f1: Features = from_grid(trees, T, X, noise="kpz", truncation=8, scale=0.1, solver="hopf-cole", substeps=1,
                         derivative="centred")
f2: Features = from_grid([psi, square], T, X, Y, noise="white", truncation=(4, 4), scale=1.0, solver="stabilised",
                         substeps=5)
f3: Features = from_grid([psi, square], T, X, Y, Z, noise="lattice", scale=1.0)
f4: Features = from_grid([psi], T, X, noise=None, scale=0.1, solver="nors", boundary="dirichlet")
f5: Features = from_grid([psi], T, X, Y, noise="white", truncation=4, scale=1.0, solver="stabilised", substeps=5)
f6: Features = from_grid([psi], T, X, noise="white", truncation=4, scale=1.0, solver="stabilised", substeps=5)
