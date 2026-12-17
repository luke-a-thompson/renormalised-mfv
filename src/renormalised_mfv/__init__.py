"""BPHZ-renormalized model feature vectors.

    from renormalised_mfv import I, Stabilised, WhiteNoise, from_grid, xi

    psi = I(xi)
    features = from_grid([psi, psi**2, I(psi**2)], T, X, Y, noise=WhiteNoise(9), scale=1.0, solver=Stabilised(5))
    mfv = features.build(W)                     # [B, T, X, Y, 3], renormalized

Lower levels: renormalised_mfv.mfv (Features, schemes) and renormalised_mfv.bphz (trees, moments, BPHZ).
"""
from .grid import NORS, HopfCole, KPZNoise, LatticeNoise, Stabilised, WhiteNoise, from_grid, solver_of
from .mfv.features import Features
from .symbols import D, Convolved, Dx, Dy, Dz, Field, I, Noise, NoisyProduct, Product, Tree, u0, xi

__all__ = [
    "from_grid", "Features",
    "xi", "u0", "I", "D", "Dx", "Dy", "Dz", "Field",
    "Tree", "Noise", "Convolved", "Product", "NoisyProduct",
    "WhiteNoise", "KPZNoise", "LatticeNoise", "NORS", "Stabilised", "HopfCole", "solver_of",
]
