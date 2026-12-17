"""BPHZ-renormalized model feature vectors.

    from renormalised_mfv import I, from_grid, xi

    psi = I(xi)
    features = from_grid([psi, psi**2, I(psi**2)], T, X, Y, noise="white", truncation=9, scale=1.0,
                         solver="stabilised", substeps=5)
    mfv = features.build(W)                     # [B, T, X, Y, 3], renormalized

The classes of the tree grammar (Convolved, Product, ...) and D(tree, axis) are in renormalised_mfv.symbols.
Lower levels: renormalised_mfv.mfv (Features and the schemes of from_grid) and renormalised_mfv.bphz (trees as
tuples, Scheme, exact moments and the BPHZ recursion).
"""
from .grid import from_grid, solver_of
from .mfv.features import Features
from .symbols import Dx, Dy, Dz, Field, I, Tree, u0, xi

__all__ = ["from_grid", "solver_of", "Features", "Tree", "xi", "u0", "I", "Dx", "Dy", "Dz", "Field"]
