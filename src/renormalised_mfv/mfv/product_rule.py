"""I[(d_x F)(d_x G)] in 1D through the product rule, for data whose solver never forms the product of derivatives.

Let F = I[f] + (heat flow of F_0), and G likewise. Since (d_t - eps d_x^2)(F G) = f G + g F - 2 eps (d_x F)(d_x G),

    I[(d_x F)(d_x G)] = ( heat flow of F_0 G_0 + I[f G + g F] - F G ) / (2 eps).

I[f G + g F] is taken in the Ito sense: each noise increment multiplies the value before it. The Hopf-Cole solver of KPZ
computes this form (an Ito step of the stochastic heat equation, then a logarithm). Only the fluctuations
are taken from it. The expectation that BPHZ subtracts is still that of the tree on the scheme, so the raw and
renormalized features differ by exactly the same counterterm as with the direct product.
"""
from __future__ import annotations

import torch

from ..bphz import INT, XI
from ..bphz.trees import noises


def _differentiated(tree):
    return any(sum(edge.d) or (edge.kind == INT and _differentiated(edge.child)) for edge in tree)


def gradient_factors(tree):
    """The two factors of I[(d_x F)(d_x G)], None for a tree without derivatives, an error for any other tree.

    A factor is XI for F = I[xi], or the name of a field that solves the heat equation without a source."""
    if not _differentiated(tree):
        return None
    if len(tree) == 1 and tree[0].kind == INT and not sum(tree[0].d) and len(tree[0].child) == 2:
        edges = tree[0].child
        if all(e.d == (1,) and (e.is_field or (len(e.child) == 1 and e.child[0].kind == XI)) for e in edges):
            return tuple(e.kind if e.is_field else XI for e in edges)
    raise NotImplementedError(f"The product rule covers I[(d_x F)(d_x G)] in 1D with F and G equal to I[xi] or an "
                              f"initial path (height 2), not {tree}.")


def gradient_product(features, tree, rates, paths, *, renormalized):
    """The path of ``tree`` = I[(d_x F)(d_x G)] for one batch of noise rates and field paths."""
    scheme, rho = features.scheme, tree[0].child
    kinds = gradient_factors(tree)
    path = {kind: scheme.integrate(rates) if kind == XI else paths[kind] for kind in set(kinds)}
    F, G = (path[kind] for kind in kinds)
    value = -F * G
    for kind, other in zip(kinds, (G, F)):
        if kind == XI:                   # a left source already pairs slice n with the increment that follows it
            before = other if scheme.lag else torch.cat((other[:, :1], other[:, :-1]), dim=1)
            value = value + scheme.integrate(rates * before)
    if XI not in kinds:
        value = value + scheme.initial(F[:, 0] * G[:, 0])
    value = value / (2 * features.eps)
    if noises(rho) == 2:
        full = (scheme.T,) + scheme.shape
        value = value + (features.linear_variance_grid / (2 * features.eps)).to(value)       # mean zero
        if not (renormalized and features.bphz.divergent(rho)):
            expectation = -features.bphz.counterterm(rho).expand(full)
            value = value + scheme.integrate(expectation[None].to(value))
    return value
