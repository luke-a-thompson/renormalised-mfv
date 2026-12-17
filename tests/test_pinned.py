"""from_grid end to end, against values pinned in tests/pinned.npz: both solvers ("nors" and "stabilised"), the
Hopf-Cole product rule, every noise law and dimension, and the three ways of building.

After an intended numerical change, write the file again with ``python tests/test_pinned.py``.
"""
from pathlib import Path

import numpy as np
import pytest
import torch

from renormalised_mfv import Dx, Dy, Field, I, from_grid, u0, xi

PINNED = Path(__file__).with_name("pinned.npz")
psi = I(xi)
T = np.linspace(0, 0.05, 6)
# periodic grids are rings of distinct points; Dirichlet and Neumann grids store both endpoints
X1, X2, X3 = (np.linspace(0, 1, n, endpoint=False) for n in (8, 6, 4))
CLOSED = np.linspace(0, 1, 9)
REPEATED = np.linspace(0, 1, 7)      # a 2D solver that wraps over all stored points of a grid with both endpoints
RD = [psi, u0, psi**2, I(psi), I(psi**2), I(psi**3)]
KPZ = [psi, u0, I(Dx(psi)**2), I(Dx(psi) * Dx(u0)), I(Dx(u0)**2)]
PAM = [psi, xi * psi, I(xi * psi), I(psi**2) * psi]
PHI4 = [psi, psi**2, psi**3, I(psi**3), I(psi**2) * psi]

# name -> (trees, spatial axes, options of from_grid)
CASES = {
    "1d-nors-white": (RD, (X1,), dict(noise="white", truncation=4, scale=0.7)),
    "1d-nors-kpz-centred": (KPZ, (X1,), dict(noise="kpz", truncation=4, scale=0.7, stencil="centred")),
    "1d-nors-dirichlet": (RD + [Dx(psi) * Dx(u0)], (CLOSED,), dict(
        noise="white", truncation=4, scale=0.7, boundary="dirichlet")),
    "1d-nors-longer-period": (PAM, (X1,), dict(noise="white", truncation=4, scale=0.7, period=2.0)),
    "1d-nors-raw": (RD, (CLOSED,), dict(noise=None, scale=0.7, boundary="neumann")),
    "1d-stabilised-white": (RD + [Dx(psi)**2], (X1,), dict(
        noise="white", truncation=4, scale=0.7, solver="stabilised", substeps=3)),
    "1d-stabilised-dirichlet": (PAM + [u0], (CLOSED,), dict(
        noise="white", truncation=4, scale=0.7, solver="stabilised", substeps=2, boundary="dirichlet")),
    "1d-hopf-cole": (KPZ, (X1,), dict(
        noise="kpz", truncation=4, scale=0.7, solver="hopf-cole", substeps=2, stencil="centred")),
    "1d-lattice": (PHI4, (X3,), dict(noise="lattice", scale=0.7)),
    "2d-nors-white": (PAM + [psi**2, u0, Dx(psi) * Dy(psi)], (X2, X2), dict(
        noise="white", truncation=(2, 3), scale=0.7)),
    "2d-nors-backward": ([psi, Dx(psi)**2, I(Dy(psi)**2)], (X2, X2), dict(
        noise="white", truncation=2, scale=0.7, stencil="backward")),
    "2d-stabilised-white": (PAM + [psi**2, u0, Dx(psi) * Dy(psi)], (X2, X2), dict(
        noise="white", truncation=2, scale=0.7, solver="stabilised", substeps=2, eps=0.5)),
    "2d-stabilised-repeated-endpoint": (PAM + [psi**2, u0, Dx(psi) * Dy(psi)], (REPEATED, REPEATED), dict(
        noise="white", truncation=2, scale=0.7, solver="stabilised", substeps=2, period=1.0)),
    "2d-field-in-counterterm": ([xi * I(xi * u0), xi * psi * u0, psi * Field("v")], (X2, X2), dict(
        noise="white", truncation=2, scale=0.7, taylor="ignore")),
    "3d-lattice": (PHI4, (X3, X3, X3), dict(noise="lattice", scale=0.7, solver="stabilised", substeps=2)),
}


def inputs(features, batch=2, seed=0):
    """Cumulative noise [B, T, *shape], an initial condition [*shape] and the path of the field v [T, *shape]."""
    generator = torch.Generator().manual_seed(seed)
    s = features.scheme
    if s.basis is None:
        dW = torch.randn((batch, s.T - 1) + s.shape, generator=generator, dtype=torch.float64) * s.dt ** 0.5
    else:                                            # in the span of the declared noise, as the data is
        dW = torch.randn((batch, s.T - 1) + tuple(len(b) for b in s.basis), generator=generator,
                         dtype=torch.float64) * s.dt ** 0.5
        for axis, b in enumerate(s.basis, start=2):
            dW = torch.movedim(torch.movedim(dW, axis, -1) @ b, -1, axis)
    W = torch.cat((torch.zeros_like(dW[:, :1]), dW.cumsum(1)), dim=1)
    points = torch.stack(torch.meshgrid(*(torch.arange(n) / (n - 1) for n in s.shape), indexing="ij")).sum(0)
    U0 = torch.sin(2 * torch.pi * points).to(torch.float64)
    v = torch.cos(torch.arange(s.T, dtype=torch.float64)).reshape((-1,) + (1,) * s.dim) + U0
    return W, U0, v


def setup(name):
    trees, axes, options = CASES[name]
    features = from_grid(trees, T, *axes, **options)
    W, U0, v = inputs(features)
    fields = {"v": v} if "v" in features.fields else None
    if name == "1d-lattice":                         # pinned when its input carried the noise amplitude
        W = W / options["scale"]
    if name == "2d-field-in-counterterm":            # E[xi I[xi u0]] depends on u0
        features, U0 = features.condition_on(U0), None
    return features, W, U0, fields


def compute(name):
    features, W, U0, fields = setup(name)
    renormalized = [True, False] if CASES[name][2]["noise"] else [False]
    return {f"{name}/{'renormalized' if arm else 'raw'}": features.build(
        W, U0, renormalized=arm, fields=fields).numpy() for arm in renormalized}, features


def diagnostics(name, features):
    out = {f"{name}/variance": features.linear_variance_grid.numpy()}
    out.update({f"{name}/subtracted/{label}": value for label, value in features.subtracted_expectations().items()})
    return out


DIAGNOSED = ["1d-nors-white", "1d-nors-dirichlet", "1d-stabilised-white", "2d-nors-white", "3d-lattice"]


def everything():
    out = {}
    for name in CASES:
        values, features = compute(name)
        out.update(values)
        if name in DIAGNOSED:
            out.update(diagnostics(name, features))
    return out


def close(found, expected):
    scale = max(float(np.abs(expected).max()), 1e-300)
    return found.shape == expected.shape and float(np.abs(found - expected).max()) <= 1e-9 * scale


@pytest.mark.parametrize("name", CASES)
def test_build_equals_the_pinned_values(name):
    pinned = np.load(PINNED)
    values, features = compute(name)
    if name in DIAGNOSED:
        values.update(diagnostics(name, features))
    assert set(values) == {key for key in pinned.files if key.startswith(name + "/")}
    for key, value in values.items():
        assert close(value, pinned[key]), key


@pytest.mark.parametrize("name", CASES)
def test_build_batches_equals_build(name):
    features, W, U0, fields = setup(name)
    for arm in ([True, False] if CASES[name][2]["noise"] else [False]):
        whole = features.build(W, U0, renormalized=arm, fields=fields)
        parts = features.build_batches(W, U0, batch_size=1, renormalized=arm, fields=fields)
        assert torch.allclose(whole, parts, rtol=1e-12, atol=1e-12 * float(whole.abs().max()))
    if U0 is None:
        return
    per_sample = features.build_batches(W, U0.expand((len(W),) + U0.shape), batch_size=1, renormalized=False,
                                        fields=fields)
    whole = features.build(W, U0, renormalized=False, fields=fields)
    assert torch.allclose(per_sample, whole, rtol=1e-12, atol=1e-12 * float(whole.abs().max()))


@pytest.mark.parametrize("name", ["1d-nors-white", "1d-nors-kpz-centred", "1d-stabilised-white", "1d-lattice",
                                  "2d-nors-white", "2d-stabilised-white", "3d-lattice"])
def test_streaming_equals_build(name):
    features, W, U0, _ = setup(name)
    # build takes cumulative noise; the stream takes its increments, one per step
    increments = list(torch.diff(W, dim=1).unbind(1))
    outputs, noise = features.build_from_increments(increments, U0, batch=len(W), save_every=1)
    assert torch.allclose(noise, W, rtol=0, atol=1e-12)
    for arm in (True, False):
        whole = features.build(W, U0, renormalized=arm)
        found = outputs["renormalized" if arm else "raw"]
        assert torch.allclose(found, whole, rtol=1e-9, atol=1e-9 * float(whole.abs().max())), arm
    thinned, _ = features.build_from_increments(increments, U0, batch=len(W), save_every=5, arms=("raw",))
    assert torch.equal(thinned["raw"], outputs["raw"][:, ::5])


if __name__ == "__main__":
    np.savez_compressed(PINNED, **everything())
    print(f"wrote {PINNED}")
