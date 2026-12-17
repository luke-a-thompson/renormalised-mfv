"""Must type-check without errors."""
import numpy as np

from renormalised_mfv import (NORS, Convolved, Dx, Dy, Features, Field, HopfCole, I, KPZNoise, LatticeNoise,
                              NoisyProduct, Product, Stabilised, Tree, WhiteNoise, from_grid, u0, xi)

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
f1: Features = from_grid(trees, T, X, noise=KPZNoise(8), scale=0.1, solver=HopfCole(1), stencil="centred")
f2: Features = from_grid([psi, square], T, X, Y, noise=WhiteNoise(4), scale=1.0, solver=Stabilised(5))
f3: Features = from_grid([psi, square], T, X, Y, Z, noise=LatticeNoise(), scale=1.0)
f4: Features = from_grid([psi], T, X, noise=None, scale=0.1, solver=NORS(), boundary="D")
