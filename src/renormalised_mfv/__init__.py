"""BPHZ-renormalized model feature vectors.

    from renormalised_mfv import I, from_grid, xi

    psi = I(xi)
    features = from_grid([psi, psi**2, I(psi**2)], T, X, Y, noise="white", truncation=9, scale=1.0,
                         solver="stabilised", substeps=5)
    mfv = features.build(W)                     # [B, T, X, Y, 3], renormalized

Lower levels: renormalised_mfv.mfv (Features and the schemes of from_grid) and renormalised_mfv.bphz (trees as
tuples, Scheme, exact moments and the BPHZ recursion).
"""
from .grid import from_grid, solver_of
from .mfv.features import Features
from .symbols import D, Convolved, Dx, Dy, Dz, Field, I, Noise, NoisyProduct, Product, Tree, u0, xi

__all__ = [
    "from_grid", "Features",
    "xi", "u0", "I", "D", "Dx", "Dy", "Dz", "Field",
    "Tree", "Noise", "Convolved", "Product", "NoisyProduct",
    "solver_of",
]
