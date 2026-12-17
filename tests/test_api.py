"""The typed tree API: names, errors, from_grid, conditioning on fields, and what type checkers accept."""
import json
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch

from renormalised_mfv import Dx, Dy, Features, Field, I, from_grid, solver_of, u0, xi
from renormalised_mfv.bphz import Scheme, field, integral, product
from renormalised_mfv.bphz import xi as noise_leaf

psi = I(xi)
TYPING = Path(__file__).parent / "typing"


def cumulative(features, batch, seed=0):
    """Cumulative noise drawn from the scheme's own law."""
    generator = torch.Generator().manual_seed(seed)
    s = features.scheme
    z = torch.randn((batch, s.T - 1) + tuple(len(b) for b in s.basis), generator=generator, dtype=torch.float64)
    if s.dim == 1:
        dW = torch.einsum("btj,jx->btx", z, s.basis[0])
    else:
        dW = torch.einsum("btjk,jx,ky->btxy", z, *s.basis)
    dW = dW * s.dt ** 0.5
    return torch.cat((torch.zeros_like(dW[:, :1]), dW.cumsum(1)), dim=1)


# ---------------------------------------------------------------------------------------------------- trees
def test_names():
    assert [str(t) for t in (psi, psi**2, I(psi**2), xi * psi, Dx(psi), Dx(u0) * Dx(psi), I(Dx(psi)**2))] == [
        "I[xi]", "I[xi]^2", "I[I[xi]^2]", "xi * I[xi]", "Dx I[xi]", "Dx I[xi] * Dx u0", "I[(Dx I[xi])^2]"]


def test_typed_trees_are_the_trees_of_bphz():
    leaf = integral(noise_leaf())
    assert psi.edges == leaf and (xi * psi).edges == product(noise_leaf(), leaf)
    assert I(Dx(psi)**2).edges == integral(product(integral(noise_leaf(), (1,)), integral(noise_leaf(), (1,))))
    assert (Dy(u0) * Field("v")).edges == product(field("u0", (0, 1)), field("v"))
    assert Dx(Dy(psi)) == Dy(Dx(psi)) and psi**1 == psi


def test_products_commute_and_flatten():
    assert psi * u0 == u0 * psi
    assert (psi * u0) * psi == psi**2 * u0 == psi * (u0 * psi)
    assert xi * psi * u0 == u0 * (xi * psi) == (psi * xi) * u0
    assert (psi**2)**2 == psi**4


@pytest.mark.parametrize("expression, message", [
    (lambda: xi * xi, "at most one xi"),
    (lambda: xi**2, r"Use I\(xi\)\*\*2"),
    (lambda: (xi * psi) * xi, "at most one xi"),
    (lambda: xi * (xi * psi), "at most one xi"),
    (lambda: (xi * psi)**2, "at most one xi"),
    (lambda: Dx(xi), r"Use Dx\(I\(xi\)\)"),
    (lambda: Dx(psi**2), "Differentiate its factors"),
    (lambda: Dx(xi * psi), "Differentiate its factors"),
    (lambda: I(3), "I takes a tree"),
    (lambda: psi**0, "positive integer"),
    (lambda: Field("xi"), "other than 'xi'"),
])
def test_invalid_trees_say_why(expression, message):
    with pytest.raises((TypeError, ValueError), match=message):
        expression()


# ---------------------------------------------------------------------------------------------------- from_grid
def test_phi42():
    T, X = np.linspace(0, 0.5, 21), np.linspace(0, 1, 17)
    features = from_grid([psi, psi**2, I(psi**2)], T, X, X, noise="white", truncation=5, scale=1.0,
                         solver="stabilised", substeps=3)
    assert features.names == ("I[xi]", "I[xi]^2", "I[I[xi]^2]")
    assert features.index(psi**2) == features.index("I[xi]^2") == 1
    sample = features.build(cumulative(features, 400, seed=1))[:, -1, ..., features.index(psi**2)]
    assert abs(float(sample.mean())) < 0.1 * float(features.linear_variance_grid[-1].mean())
    assert sorted(features.subtracted_expectations()) == ["I[xi]^2"]


def test_features_on_a_scheme_written_by_hand():
    """Features without from_grid: a scheme of one's own and the degree of its noise."""
    n = 6
    scheme = Scheme(times=5, dt=0.1, shape=(n,), source="left", variance=[2.0] * 4 + [0.0],
                    step=lambda u: u + 0.2 * (torch.roll(u, 1, -1) + torch.roll(u, -1, -1) - 2 * u),
                    spectrum=torch.ones(n, dtype=torch.float64))
    features = Features([psi, psi**2], scheme, noise_degree=Fraction(-5, 2))     # psi**2 has degree -1
    rates = torch.randn((500, 5, n), generator=torch.Generator().manual_seed(0), dtype=torch.float64) * 2 ** 0.5
    W = torch.cat((torch.zeros_like(rates[:, :1]), torch.cumsum(rates[:, :-1] * scheme.dt, dim=1)), dim=1)
    square = features.build(W)[..., 1]
    variance = features.linear_variance_grid
    assert float(variance[-1].min()) > 0
    assert float(square.mean(0).abs().max()) < 0.2 * float(variance.max())
    raw = features.build(W, renormalized=False)[..., 1]
    assert torch.allclose(raw - square, variance.expand_as(raw))


# ---------------------------------------------------------------------------------------------------- fields
def _field_dependent():
    T, X = np.linspace(0, 0.05, 6), np.linspace(0, 1, 7)
    features = from_grid([xi * I(xi * u0), psi], T, X, X, noise="white", truncation=2, scale=1.0,
                         taylor="ignore")
    return features, cumulative(features, 3), torch.outer(torch.sin(torch.as_tensor(X)), torch.cos(torch.as_tensor(X)))


def test_a_counterterm_that_depends_on_a_field_needs_condition_on():
    features, W, U0 = _field_dependent()
    assert features.build(W, U0, renormalized=False).shape == (3, 6, 7, 7, 2)
    with pytest.raises(NotImplementedError, match="condition_on"):
        features.build(W, U0)
    first, second = features.condition_on(U0), features.condition_on(2 * U0)
    assert not features.bphz.fields                     # the original is unchanged
    assert torch.allclose(second.build(W)[..., 0], 2 * first.build(W)[..., 0], rtol=1e-12, atol=1e-12)
    assert torch.equal(first.build(W, renormalized=False), features.build(W, U0, renormalized=False))
    # the counterterm is -E[xi I[xi u0]], linear in u0
    c1, c2 = (f.build(W, renormalized=False)[..., 0] - f.build(W)[..., 0] for f in (first, second))
    assert float(c1.abs().max()) > 0 and torch.allclose(c2, 2 * c1, rtol=1e-12, atol=1e-12)


def test_fixed_fields_cannot_be_replaced():
    features, W, U0 = _field_dependent()
    fixed = features.condition_on(U0)
    with pytest.raises(ValueError, match="fixed by condition_on"):
        fixed.build(W, U0)
    with pytest.raises(ValueError, match="one path per field"):
        features.condition_on(U0.expand(3, 7, 7))
    with pytest.raises(ValueError, match="either as U0 or in fields"):
        features.build(W, U0, fields={"u0": torch.zeros(6, 7, 7)})
    with pytest.raises(ValueError, match="Unknown fields"):
        features.build(W, U0, fields={"v": torch.zeros(6, 7, 7)})


def test_raw_features_without_a_noise_law():
    T, X = np.linspace(0, 0.1, 11), np.linspace(0, 1, 9)
    features = from_grid([psi, psi**2], T, X, noise=None, scale=0.1, boundary="dirichlet", dtype=torch.float32)
    assert features.build(torch.zeros(2, 11, 9), renormalized=False).shape == (2, 11, 9, 2)
    with pytest.raises(ValueError, match="noise law"):
        features.build(torch.zeros(2, 11, 9))


@pytest.mark.parametrize("call, message", [
    (lambda T, X: from_grid([], T, X, noise=None, scale=1.0), "at least one tree"),
    (lambda T, X: from_grid(["I[xi]"], T, X, noise=None, scale=1.0), "not a tree"),
    (lambda T, X: from_grid([psi, I(xi)], T, X, noise=None, scale=1.0), "same tree"),
    (lambda T, X: from_grid([Dx(psi)], T, X, X, X, noise="lattice", scale=1.0), "no derivative stencil"),
    (lambda T, X: from_grid([psi], T, X, X, noise="kpz", truncation=4, scale=1.0), "1D only"),
    (lambda T, X: from_grid([psi], T, X, X, X, noise="white", truncation=4, scale=1.0), "use 'lattice'"),
    (lambda T, X: from_grid([psi], T, X, X, X, noise=None, scale=1.0), "needs noise='lattice'"),
    (lambda T, X: from_grid([psi], T, X, noise="gaussian", scale=1.0), "noise must be one of"),
    (lambda T, X: from_grid([psi], T, X, noise="white", scale=1.0), "needs truncation"),
    (lambda T, X: from_grid([psi], T, X, noise="lattice", truncation=4, scale=1.0), "not noise='lattice'"),
    (lambda T, X: from_grid([psi], T, X, noise="white", truncation=(4, 4), scale=1.0), "one integer"),
    (lambda T, X: from_grid([psi], T, X, X, noise="white", truncation=4, scale=1.0, solver="hopf-cole",
                            substeps=2), "1D grid"),
    (lambda T, X: from_grid([psi], T, X, noise="white", truncation=4, scale=1.0, solver="stabilised"),
     "needs substeps"),
    (lambda T, X: from_grid([psi], T, X, noise="white", truncation=4, scale=1.0, solver="stabilised",
                            substeps=0), "positive integer"),
    (lambda T, X: from_grid([psi], T, X, noise="white", truncation=4, scale=1.0, substeps=2), "not 'nors'"),
    (lambda T, X: from_grid([psi], T, X, X, noise="white", truncation=4, scale=1.0, boundary="dirichlet"),
     "periodic"),
    (lambda T, X: from_grid([psi], T, X, noise=None, scale=1.0, boundary="D"), "boundary must be one of"),
    (lambda T, X: from_grid([I(xi * Field("v"))], T, X, noise="white", truncation=4, scale=1.0).build(
        torch.zeros(1, 11, 9)), "Missing the paths"),
    (lambda T, X: from_grid([psi], T, X, noise=None, scale=1.0, stencil="forward"), "stencil"),
])
def test_invalid_settings_say_why(call, message):
    with pytest.raises((TypeError, ValueError), match=message):
        call(np.linspace(0, 0.1, 11), np.linspace(0, 1, 9))


# ---------------------------------------------------------------------------------------------------- grids
RING = np.linspace(0, 1, 16, endpoint=False)             # a periodic grid: each point once
TIMES = np.linspace(0, 0.05, 6)


def test_a_periodic_grid_is_a_ring():
    """The heat step and the derivative wrap over the stored points; the noise has the period of the ring."""
    n, dx, dt = len(RING), RING[1] - RING[0], TIMES[1] - TIMES[0]
    scheme = from_grid([Dx(psi)], TIMES, RING, noise="white", truncation=4, scale=1.0).scheme
    laplacian = -2 * np.eye(n) + np.roll(np.eye(n), 1, 0) + np.roll(np.eye(n), -1, 0)
    step = scheme.step(torch.eye(n, dtype=torch.float64)).numpy()
    assert np.allclose(step, np.linalg.inv(np.eye(n) - dt * laplacian / dx**2), atol=1e-12)
    f = torch.sin(2 * torch.pi * torch.as_tensor(RING))
    assert torch.allclose(scheme.derivative(f, 0), (f - torch.roll(f, 1, 0)) / dx)
    x = torch.as_tensor(RING)
    assert torch.allclose(scheme.basis[0][1], 2 ** 0.5 * torch.cos(2 * torch.pi * x))    # period 1 = 16 dx
    assert scheme.stationary


def test_a_repeated_endpoint_is_refused():
    closed = np.linspace(0, 1, 17)                       # the last point repeats the first
    good = from_grid([psi, psi**2], TIMES, RING, noise="white", truncation=4, scale=1.0)
    W = cumulative(good, 3)
    repeated = torch.cat((W, W[..., :1]), dim=-1)
    features = from_grid([psi, psi**2], TIMES, closed, noise="white", truncation=4, scale=1.0)
    with pytest.raises(ValueError, match="the last point repeats the first"):
        features.build(repeated)
    with pytest.raises(ValueError, match="the last point repeats the first"):
        features.build_batches(repeated.numpy().astype(np.float32))
    features.build(repeated, renormalized=False)         # raw features do not depend on the noise law
    declared = from_grid([psi, psi**2], TIMES, closed, noise="white", truncation=4, scale=1.0, period=1.0)
    declared.build(repeated)                             # a solver that wraps over all stored points


@pytest.mark.parametrize("options", [dict(truncation=4, period=2.0), dict(truncation=2)])
def test_noise_of_another_law_is_refused(options):
    W = cumulative(from_grid([psi], TIMES, RING, noise="white", truncation=4, scale=1.0), 3)
    features = from_grid([psi, psi**2], TIMES, RING, noise="white", scale=1.0, **options)
    with pytest.raises(ValueError, match="truncation and period must be those of the data generator"):
        features.build(W)


def test_single_precision_noise_of_the_law_is_accepted():
    features = from_grid([psi, psi**2], TIMES, RING, noise="white", truncation=4, scale=1.0)
    W = cumulative(features, 3).numpy().astype(np.float32)
    assert features.build_batches(W).shape == (3, len(TIMES), len(RING), 2)


def test_derivative_beyond_the_grid():
    from renormalised_mfv import Dy
    with pytest.raises(ValueError, match="axis y, but the grid has 1 spatial axis"):
        from_grid([Dy(psi)], np.linspace(0, 0.1, 11), np.linspace(0, 1, 9), noise="white", truncation=4,
                  scale=1.0)


def test_solver_of(tmp_path):
    data = tmp_path / "data.mat"
    data.write_bytes(b"")
    Path(f"{data}.solver.json").write_text(json.dumps({"substeps": 5, "hopf_cole": False}))
    assert solver_of(data) == {"solver": "stabilised", "substeps": 5}
    Path(f"{data}.solver.json").write_text(json.dumps({"substeps": 1, "hopf_cole": True}))
    assert solver_of(data) == {"solver": "hopf-cole", "substeps": 1}


# ---------------------------------------------------------------------------------------------------- type checkers
def _expected_errors():
    lines = (TYPING / "invalid.py").read_text().splitlines()
    return {number for number, line in enumerate(lines, 1) if line.rstrip().endswith("# E")}


def _run(*command):
    return subprocess.run(command, capture_output=True, text=True, cwd=TYPING.parent.parent).stdout


@pytest.mark.skipif(shutil.which("mypy") is None and not Path(sys.prefix, "bin", "mypy").exists(),
                    reason="mypy is not installed")
def test_mypy():
    assert "Success" in _run(sys.executable, "-m", "mypy", "--strict", str(TYPING / "valid.py"))
    output = _run(sys.executable, "-m", "mypy", str(TYPING / "invalid.py"))
    flagged = {int(m) for m in re.findall(r"invalid\.py:(\d+): error", output)}
    assert flagged == _expected_errors(), output


@pytest.mark.skipif(shutil.which("pyright") is None and not Path(sys.prefix, "bin", "pyright").exists(),
                    reason="pyright is not installed")
def test_pyright():
    pyright = str(Path(sys.prefix, "bin", "pyright"))
    valid = _run(pyright, "--pythonpath", sys.executable, str(TYPING / "valid.py"))
    assert "0 errors" in valid, valid
    output = _run(pyright, "--pythonpath", sys.executable, str(TYPING / "invalid.py"))
    flagged = {int(m) for m in re.findall(r"invalid\.py:(\d+):\d+ - error", output)}
    assert flagged == _expected_errors(), output
