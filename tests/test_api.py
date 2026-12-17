"""The typed tree API: names, errors, from_grid against hand-built graphs, and what type checkers accept."""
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

from renormalised_mfv import Dx, Field, I, from_grid, solver_of, u0, xi
from renormalised_mfv.bphz import INT, XI, field, integral, product
from renormalised_mfv.bphz import xi as noise_tree
from renormalised_mfv.mfv import Features

psi = I(xi)
TYPING = Path(__file__).parent / "typing"


class HandGraph:
    """The graph protocol written out by hand, as before the typed API."""

    initial_field = "u0"

    def __init__(self, trees, noise_degree, derivative_mode=0):
        self.trees, self.output_names = trees, tuple(trees)
        self.noise_degree, self.derivative_mode = noise_degree, derivative_mode

    def to_trees(self, dim):
        trees = {name: build(dim) for name, build in self.trees.items()}
        return trees, {XI: self.noise_degree, INT: Fraction(2), "u0": Fraction(2)}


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
def test_phi42_matches_the_hand_built_graph():
    T, X = np.linspace(0, 0.5, 21), np.linspace(0, 1, 17)
    typed = from_grid([psi, psi**2, I(psi**2)], T, X, X, noise="white", truncation=5, scale=1.0,
                      solver="stabilised", substeps=3)
    hand_trees = {
        "I[xi]": lambda d: integral(noise_tree(d), (0,) * d),
        "I[xi]^2": lambda d: product(*(integral(noise_tree(d), (0,) * d),) * 2),
        "I[I[xi]^2]": lambda d: integral(product(*(integral(noise_tree(d), (0,) * d),) * 2), (0,) * d)}
    hand = Features.from_grid(HandGraph(hand_trees, Fraction(-201, 100)), T, X, X, noise_truncation=5,
                              noise_scale=1.0, method="stabilised", substeps=3)
    W = cumulative(typed, 8)
    for renormalized in (False, True):
        assert torch.equal(typed.build(W, renormalized=renormalized), hand.build(W, renormalized=renormalized))
    assert typed.names == ("I[xi]", "I[xi]^2", "I[I[xi]^2]")
    assert typed.index(psi**2) == 1
    assert sorted(typed.subtracted_expectations()) == ["I[xi]^2"]
    sample = typed.build(cumulative(typed, 400, seed=1))[:, -1, ..., typed.index(psi**2)]
    assert abs(float(sample.mean())) < 0.1 * float(typed.linear_variance_grid[-1].mean())


def test_kpz_matches_the_hand_built_graph():
    T, X = np.linspace(0, 0.2, 21), np.linspace(0, 2 * np.pi, 33)
    trees = [psi, u0, I(psi), I(u0), I(Dx(psi)**2), I(Dx(psi) * Dx(u0)), I(Dx(u0)**2)]
    d1 = (1,)
    hand_trees = {
        "I[xi]": lambda d: integral(noise_tree(d), (0,)),
        "u0": lambda d: field("u0", (0,)),
        "I[I[xi]]": lambda d: integral(integral(noise_tree(d), (0,)), (0,)),
        "I[u0]": lambda d: integral(field("u0", (0,)), (0,)),
        "I[(Dx I[xi])^2]": lambda d: integral(product(*(integral(noise_tree(d), d1),) * 2), (0,)),
        "I[Dx I[xi] * Dx u0]": lambda d: integral(product(integral(noise_tree(d), d1), field("u0", d1)), (0,)),
        "I[(Dx u0)^2]": lambda d: integral(product(field("u0", d1), field("u0", d1)), (0,))}
    for solver, method in (({"solver": "nors"}, {"method": "nors"}),
                           ({"solver": "stabilised", "substeps": 2}, {"method": "stabilised", "substeps": 2})):
        typed = from_grid(trees, T, X, noise="kpz", truncation=16, scale=0.1, stencil="centred", kappa=0, **solver)
        hand = Features.from_grid(HandGraph(hand_trees, Fraction(-3, 2), derivative_mode=2), T, X,
                                  noise_truncation=16, noise_law="kpz", noise_scale=0.1, boundary="P",
                                  ic_boundary="P", **method)
        assert typed.names == tuple(hand_trees)
        W, U0 = cumulative(typed, 4), torch.sin(torch.as_tensor(X))
        for renormalized in (False, True):
            assert torch.equal(typed.build(W, U0, renormalized=renormalized),
                               hand.build(W, U0, renormalized=renormalized))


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
    (lambda T, X: from_grid([psi], T, X, noise="white", truncation=4, scale=1.0, solver="stabilised",
                            substeps=2, ic_boundary="dirichlet"), "one boundary"),
    (lambda T, X: from_grid([I(xi * Field("v"))], T, X, noise="white", truncation=4, scale=1.0).build(
        torch.zeros(1, 11, 9)), "Missing the paths"),
    (lambda T, X: from_grid([psi], T, X, noise=None, scale=1.0, stencil="forward"), "stencil"),
])
def test_invalid_settings_say_why(call, message):
    with pytest.raises((TypeError, ValueError), match=message):
        call(np.linspace(0, 0.1, 11), np.linspace(0, 1, 9))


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
