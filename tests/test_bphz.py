"""renormalised_mfv.bphz against the mathematics, on grids small enough for brute force (tests/bphz_reference.py).

The schemes below are written here and cover the three source conventions, explicit and implicit steps, one and
two dimensions, a periodic grid stored with both endpoints, and noise laws or steps that are not translation
invariant. The NORS adapters are tested in FNO-is-already-clean (test_bphz_nors.py).
"""
import functools
import itertools
import math
import weakref
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest
import torch

from bphz_reference import Reference, all_cuts
from renormalised_mfv.bphz import BPHZ, INT, XI, Scheme, cuts, degree, field, integral, noises, product, xi

# ---------------------------------------------------------------------- schemes
def _roll_sum(u, dim):
    return sum(torch.roll(u, shift, axis) for axis in range(-dim, 0) for shift in (1, -1))


def _fourier_rows(points, count, weights=(1.0, 0.7, 0.7)):
    """Constant, cosine and sine with equal weights for the pair: a translation-invariant covariance."""
    x = torch.arange(points, dtype=torch.float64) / count
    rows = torch.stack([torch.ones_like(x), math.sqrt(2) * torch.cos(2 * math.pi * x),
                        math.sqrt(2) * torch.sin(2 * math.pi * x)])
    return rows * torch.tensor(weights, dtype=torch.float64)[:, None]


def _random_rows(modes, points, seed):
    return 0.6 * torch.randn((modes, points), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _implicit(n, coefficient):
    eye = torch.eye(n, dtype=torch.float64)
    laplacian = torch.roll(eye, 1, 0) + torch.roll(eye, -1, 0) - 2 * eye
    matrix = torch.linalg.inv(eye - coefficient[:, None] * laplacian)
    return lambda u: u @ matrix.T


def _one_dimension(source, *, step="explicit", basis="fourier", duplicate=False):
    n, dx = 5, 0.2
    if step == "explicit":
        operator = lambda u: u + 0.2 * (_roll_sum(u, 1) - 2 * u)
    elif step == "drift":                                # a kernel that is not even in space
        operator = lambda u: u + 0.2 * (_roll_sum(u, 1) - 2 * u) + 0.15 * (torch.roll(u, 1, -1) - u)
    else:
        varying = 1 + 0.5 * torch.sin(2 * math.pi * torch.arange(n, dtype=torch.float64) / n)
        operator = _implicit(n, 0.3 * (varying if step == "varying" else torch.ones(n, dtype=torch.float64)))
    slope = lambda f: (torch.roll(f, -1, -1) - torch.roll(f, 1, -1)) / (2 * dx)
    if duplicate:                                        # the last stored point repeats the first
        close = lambda op: lambda u: torch.cat((op(u[..., :n]), op(u[..., :n])[..., :1]), dim=-1)
        operator, slope = close(operator), close(slope)
    points = n + 1 if duplicate else n
    return dict(times=4, dt=0.1, shape=(points,), step=operator, source=source, duplicate=duplicate,
                derivative=lambda f, axis: slope(f),
                variance=[1.5, 2.0, 1.2, 0.0] if source == "left" else [0.0, 2.0, 1.2, 2.8],
                basis=[_fourier_rows(points, n) if basis == "fourier" else
                       _random_rows(7 if basis == "oversampled" else 3, points, 7)])


def _two_dimensions(*, basis="fourier"):
    n, dx = 3, 1.0 / 3
    rows = [_fourier_rows(n, n, (1.0, 0.6, 0.6))] * 2 if basis == "fourier" else \
        [_random_rows(2, n, 11), _random_rows(2, n, 12)]
    return dict(times=3, dt=0.1, shape=(n, n), source="right_out", variance=[0.0, 2.0, 1.3], basis=rows,
                step=lambda u: u + 0.15 * (_roll_sum(u, 2) - 4 * u),
                derivative=lambda f, axis: (torch.roll(f, -1, axis - 2) - torch.roll(f, 1, axis - 2)) / (2 * dx))


SPECS = {                                                # name -> (keyword arguments of Scheme, stationary?)
    "1d-right_in-implicit": (lambda: _one_dimension("right_in", step="implicit"), True),
    "1d-right_out-explicit": (lambda: _one_dimension("right_out"), True),
    "1d-left-explicit": (lambda: _one_dimension("left"), True),
    "1d-right_out-drift": (lambda: _one_dimension("right_out", step="drift"), True),
    "1d-endpoint-stored": (lambda: _one_dimension("right_in", step="implicit", duplicate=True), True),
    "1d-noise-not-invariant": (lambda: _one_dimension("right_in", step="implicit", basis="random"), False),
    "1d-step-not-invariant": (lambda: _one_dimension("right_out", step="varying"), False),
    "1d-more-modes-than-points": (lambda: _one_dimension("right_in", step="implicit", basis="oversampled"), False),
    "2d-right_out": (lambda: _two_dimensions(), True),
    "2d-noise-not-invariant": (lambda: _two_dimensions(basis="random"), False),
}
DEGREES = {                                              # every catalogue tree is divergent in the first set
    "strongly-singular": {XI: Fraction(-13, 5), INT: 2, "U": Fraction(1, 2)},
    "kpz-like": {XI: Fraction(-151, 100), INT: 2, "U": Fraction(1, 2)},
}


# ---------------------------------------------------------------------- trees
def _zero(n):
    return (0,) * n


def _dx(n):
    return (1,) + (0,) * (n - 1)


def psi(n):
    return integral(xi(n), _zero(n))


def dpsi(n):
    return integral(xi(n), _dx(n))


LINEAR = {                                               # every root factor has at most one noise
    "xi^2": lambda n: product(xi(n), xi(n)),
    "xi*I[xi]": lambda n: product(xi(n), psi(n)),
    "I[xi]^2": lambda n: product(psi(n), psi(n)),
    "(DI[xi])^2": lambda n: product(dpsi(n), dpsi(n)),
    "xi*DI[xi]": lambda n: product(xi(n), dpsi(n)),
    "I[xi]^4": lambda n: product(*[psi(n)] * 4),
    "(Dxi)*I[Dxi]": lambda n: product(((XI, _dx(n), ()),), integral(((XI, _dx(n), ()),), _zero(n))),
    "U*xi*I[xi]": lambda n: product(field("U", _zero(n)), xi(n), psi(n)),
    "xi*I[U*xi]": lambda n: product(xi(n), integral(product(field("U", _zero(n)), xi(n)), _zero(n))),
}
NESTED = {                                               # a root factor is itself nonlinear in the noise
    "I[xi]^2*I[I[xi]^2]": lambda n: product(psi(n), psi(n), integral(product(psi(n), psi(n)), _zero(n))),
    "I[xi]^2*I[xi^2]": lambda n: product(psi(n), psi(n), integral(product(xi(n), xi(n)), _zero(n))),
    "I[xi]*I[I[xi]^3]": lambda n: product(psi(n), integral(product(*[psi(n)] * 3), _zero(n))),
    "xi*I[xi*I[xi]^2]": lambda n: product(xi(n), integral(product(xi(n), psi(n), psi(n)), _zero(n))),
    "(DI[(DI[xi])^2])^2": lambda n: product(*[integral(product(dpsi(n), dpsi(n)), _dx(n))] * 2),
}
SIX = {"I[xi]^3*I[I[xi]^3]": lambda n: product(*[psi(n)] * 3, integral(product(*[psi(n)] * 3), _zero(n)))}
CATALOGUE = {**LINEAR, **NESTED, **SIX}


def tree_names(spec):
    """The trees the package covers on a scheme: nested ones need translation invariance."""
    names = list(LINEAR)
    if SPECS[spec][1]:
        names += list(NESTED) + (list(SIX) if spec.startswith("1d") else [])
    return names


# Check every tree and both degree laws on the implicit reference scheme.
# Other schemes exercise their distinct stencils, timing and invariance properties.
def cases():
    for spec in SPECS:
        if spec == "1d-right_in-implicit":
            for law in DEGREES:
                for name in tree_names(spec):
                    yield spec, law, name
            continue
        names = ["xi*I[xi]", "(DI[xi])^2", "xi*I[U*xi]"]
        if SPECS[spec][1]:
            names += ["I[xi]^2*I[I[xi]^2]", "(DI[(DI[xi])^2])^2"]
        if spec == "1d-left-explicit":
            names += list(SIX)
        for name in names:
            yield spec, "strongly-singular", name


CASES = list(cases())
FEATURE_CASES = [(spec, law, name, arm) for spec, law, name in CASES
                 for arm in (False, True) if arm or law == "strongly-singular"]
DIVERGENT = [("1d-right_in-implicit", "strongly-singular", "I[xi]^2*I[I[xi]^2]"),
             ("1d-left-explicit", "strongly-singular", "xi*I[xi]"),
             ("1d-noise-not-invariant", "strongly-singular", "xi*I[U*xi]"),
             ("1d-endpoint-stored", "kpz-like", "(DI[xi])^2")]


@functools.lru_cache(maxsize=1)
def setup(spec, law):
    """(package, reference, field paths) for a scheme and a set of degrees, shared by the tests."""
    arguments = SPECS[spec][0]()
    grid = (arguments["times"],) + tuple(arguments["shape"])
    U = 1 + 0.3 * torch.sin(torch.arange(math.prod(grid), dtype=torch.float64)).reshape(grid)
    if arguments.get("duplicate"):
        U[..., -1] = U[..., 0]
    package = BPHZ(Scheme(**arguments), DEGREES[law], fields={"U": U[None]}, taylor="ignore")
    return package, Reference(arguments, DEGREES[law], fields={"U": U}), {"U": U[None]}


def close(actual, expected, scale, tolerance=1e-9):
    return float((torch.as_tensor(actual) - expected).abs().max()) <= tolerance * float(scale)


def size(reference, tree):
    """A number of the homogeneity of the tree, to measure errors against."""
    return reference.value(reference.raw(tree), torch.ones(reference.m, dtype=torch.float64)).abs().max()


# ---------------------------------------------------------------------- trees and cuts
def test_cuts_of_a_power_are_binomial():
    n = 5
    factor = psi(1)
    found = cuts(product(*[factor] * n))
    for k in range(n + 1):                               # keep k whole factors, cut off the others
        assert found[(product(*[factor] * k), product(*[factor] * (n - k)), False)] == math.comb(n, k)
    assert sum(found.values()) == 3 ** n                 # each factor: cut, kept, or kept without its noise


@pytest.mark.parametrize("name", CATALOGUE)
def test_cuts_agree_with_enumeration_of_edge_subsets(name):
    tree = CATALOGUE[name](1)
    expected = Counter((kept, tuple(sorted(cut)), inner) for kept, cut, inner in all_cuts(tree))
    assert cuts(tree) == expected


@pytest.mark.parametrize("name, law, value, count", [
    ("I[xi]^2*I[I[xi]^2]", "strongly-singular", Fraction(-2, 5), 4),
    ("(DI[xi])^2", "kpz-like", Fraction(-51, 50), 2),
    ("(DI[(DI[xi])^2])^2", "kpz-like", Fraction(-1, 25), 4),
    ("U*xi*I[xi]", "kpz-like", Fraction(-13, 25), 2),
])
def test_degree_and_number_of_noises(name, law, value, count):
    tree = CATALOGUE[name](1)
    assert degree(tree, DEGREES[law]) == value and noises(tree) == count


# ---------------------------------------------------------------------- the scheme
@pytest.mark.parametrize("spec", SPECS)
def test_translation_invariance_is_detected(spec):
    package, _, _ = setup(spec, "strongly-singular")
    assert package.scheme.stationary is SPECS[spec][1]


def test_local_change_in_step_gives_spatially_varying_variance():
    scale = torch.tensor([1., 1., .5, 1.], dtype=torch.float64)
    scheme = Scheme(times=2, dt=1., shape=(4,), source="right_in", step=lambda u: u * scale,
                    basis=[torch.eye(4)], variance=[0., 1.])
    package = BPHZ(scheme, DEGREES["strongly-singular"])
    variance = -package.counterterm(product(psi(1), psi(1)))
    torch.testing.assert_close(variance[1], scale.square())


@pytest.mark.parametrize("source", ["right_in", "right_out"])
def test_nonstationary_right_source_with_noise_at_zero(source):
    # xi_0 has variance, but I[xi] ignores it. Later impulses must still contribute.
    scheme = Scheme(times=4, dt=1., shape=(2,), source=source, step=lambda u: u,
                    basis=[torch.diag(torch.tensor([1., 2.]))], variance=[3., 1., 0., 2.])
    assert not scheme.stationary
    package = BPHZ(scheme, DEGREES["strongly-singular"])
    for a, b, expected in [
        (xi(1), xi(1), [3., 1., 0., 2.]),
        (xi(1), psi(1), [0., 1., 0., 2.]),
        (psi(1), psi(1), [0., 1., 1., 3.]),
    ]:
        variance = torch.tensor(expected, dtype=torch.float64)[:, None] * torch.tensor([1., 4.])
        torch.testing.assert_close(package.counterterm(product(a, b)), -variance)


@pytest.mark.parametrize("arguments", [dict(source="middle"), dict(spectrum=torch.ones(5)), dict(basis=None)])
def test_scheme_rejects_inconsistent_arguments(arguments):
    with pytest.raises(ValueError):
        Scheme(**{**_one_dimension("right_in"), **arguments})


def test_noise_law_by_spectrum_equals_the_law_by_basis():
    arguments = _one_dimension("right_in", step="implicit")
    covariance = arguments["basis"][0].T @ arguments["basis"][0]
    by_spectrum = dict(arguments, basis=None, spectrum=torch.fft.fft(covariance[0]).real)
    for name in ("xi*I[xi]", "I[xi]^4", "I[xi]^2*I[I[xi]^2]"):
        tree = CATALOGUE[name](1)
        first, second = (BPHZ(Scheme(**a), DEGREES["strongly-singular"], taylor="ignore").counterterm(tree)
                         for a in (arguments, by_spectrum))
        assert close(first, second, second.abs().max(), 1e-11)


# ---------------------------------------------------------------------- counterterms and features, brute force
@pytest.mark.parametrize("spec, law, name", CASES)
def test_counterterm_equals_brute_force(spec, law, name):
    package, reference, _ = setup(spec, law)
    tree = CATALOGUE[name](package.scheme.dim)
    expected, found = reference.counterterm(tree), package.counterterm(tree)
    assert close(0.0 if found is None else found, expected, size(reference, tree))


@pytest.mark.parametrize("spec, law, name, renormalized", FEATURE_CASES)
def test_features_equal_brute_force(spec, law, name, renormalized):
    package, reference, fields = setup(spec, law)
    dim = package.scheme.dim
    tree = CATALOGUE[name](dim)
    trees = [tree, integral(tree, _zero(dim)), integral(tree, _dx(dim))]
    if reference.m ** (noises(tree) + 1) * math.prod(reference.grid) <= 2e7:        # the dense polynomial fits
        trees.append(product(tree, psi(dim)))            # also as a part cut out of a larger tree
    generator = torch.Generator().manual_seed(3)
    for _ in range(2):
        z = torch.randn(reference.m, generator=generator, dtype=torch.float64)
        found = package.evaluate(trees, reference.xi(z)[None], fields, renormalized=renormalized)
        for t, value in zip(trees, found):
            expected = reference.value(reference.hat(t) if renormalized else reference.raw(t), z)
            assert close(value[0], expected, max(float(expected.abs().max()), float(size(reference, t)) * 1e-3)), t


def test_evaluation_releases_batch_without_cyclic_collection():
    package = BPHZ(Scheme(**_one_dimension("right_in")), DEGREES["kpz-like"])
    batch = torch.zeros((2, 4, 5), dtype=torch.float64)
    ref = weakref.ref(batch)
    package.evaluate([psi(1)], batch)
    del batch
    assert ref() is None


@functools.lru_cache(maxsize=None)
def quadrature(variables, nodes):
    """Points [N, variables] and weights [N] exact for polynomials of degree < 2 * nodes in each variable."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / math.sqrt(2 * math.pi)
    points = torch.tensor(list(itertools.product(x, repeat=variables)), dtype=torch.float64)
    weights = torch.tensor(list(itertools.product(w, repeat=variables)), dtype=torch.float64).prod(dim=1)
    return points, weights


@pytest.mark.parametrize("spec, law, name", DIVERGENT)
def test_divergent_trees_have_exactly_zero_mean(spec, law, name):
    """E[hat(rho)] = 0, by exact quadrature of the package's own output over the Gaussian variables."""
    package, reference, fields = setup(spec, law)
    tree = CATALOGUE[name](package.scheme.dim)
    assert package.divergent(tree)
    points, weights = quadrature(reference.m, 3 if noises(tree) <= 4 else 4)
    samples = (points @ reference.noise.flatten(1)).reshape((-1,) + reference.grid)
    raw, hat = (package.evaluate([tree], samples, fields, renormalized=arm)[0] for arm in (False, True))
    mean = torch.tensordot(weights, hat, dims=([0], [0]))
    assert float(mean.abs().max()) <= 1e-10 * float(torch.tensordot(weights, raw.abs(), dims=([0], [0])).max())


# ---------------------------------------------------------------------- closed forms
@pytest.mark.parametrize("power", [2, 3, 4])
@pytest.mark.parametrize("spec", ["1d-right_in-implicit", "2d-noise-not-invariant"])
def test_renormalized_powers_are_hermite_polynomials(spec, power):
    arguments = SPECS[spec][0]()
    package = BPHZ(Scheme(**arguments), {XI: Fraction(-201, 100), INT: 2})          # no cut needs taylor='ignore'
    reference = Reference(arguments, {XI: Fraction(-201, 100), INT: 2})
    dim = package.scheme.dim
    response = reference.integrate(reference.noise)                                 # I[xi] = sum_i z_i response_i
    C = (response ** 2).sum(dim=0)
    z = torch.randn(reference.m, generator=torch.Generator().manual_seed(power), dtype=torch.float64)
    P = torch.tensordot(z, response, dims=([0], [0]))
    hermite = {2: P ** 2 - C, 3: P ** 3 - 3 * C * P, 4: P ** 4 - 6 * C * P ** 2 + 3 * C ** 2}[power]
    found = package.evaluate([product(*[psi(dim)] * power)], reference.xi(z)[None])[0][0]
    assert close(found, hermite, (P.abs() ** power).max())


@pytest.mark.parametrize("name", ["xi*I[xi]", "I[xi]^4", "I[xi]^2*I[I[xi]^2]", "I[xi]^3*I[I[xi]^3]"])
def test_counterterm_scales_with_the_noise_strength(name):
    arguments, tree, s = _one_dimension("right_in", step="implicit"), CATALOGUE[name](1), 1.7
    scaled = dict(arguments, variance=[s ** 2 * v for v in arguments["variance"]])
    first, second = (BPHZ(Scheme(**a), DEGREES["strongly-singular"], taylor="ignore").counterterm(tree)
                     for a in (arguments, scaled))
    assert close(second, s ** noises(tree) * first, second.abs().max(), 1e-11)


def test_trees_with_an_odd_number_of_noises_have_no_counterterm():
    package, reference, _ = setup("1d-right_in-implicit", "strongly-singular")
    tree = product(psi(1), psi(1), psi(1))
    assert package.counterterm(tree) is None and float(reference.counterterm(tree).abs().max()) == 0.0


@pytest.mark.parametrize("spec", ["1d-right_in-implicit", "2d-noise-not-invariant"])
def test_nothing_is_subtracted_when_no_tree_is_divergent(spec):
    arguments = SPECS[spec][0]()
    package = BPHZ(Scheme(**arguments), {XI: Fraction(1, 10), INT: 2, "U": 0})
    reference, fields = setup(spec, "kpz-like")[1:]
    trees = [CATALOGUE[name](package.scheme.dim) for name in tree_names(spec)]
    sample = reference.xi(torch.randn(reference.m, generator=torch.Generator().manual_seed(1), dtype=torch.float64))
    raw, hat = (package.evaluate(trees, sample[None], fields, renormalized=arm) for arm in (False, True))
    assert all(torch.equal(a, b) for a, b in zip(raw, hat)) and not package.counterterms


# ---------------------------------------------------------------------- what the package refuses
def test_refuses_a_counterterm_that_needs_taylor_terms():
    scheme = Scheme(**_one_dimension("right_in", step="implicit"))
    tree = product(xi(1), integral(product(xi(1), psi(1), psi(1)), (0,)))            # xi I[xi] of degree -6/5 inside
    sample = torch.zeros((1, 4, 5), dtype=torch.float64)
    with pytest.raises(NotImplementedError, match="derivative counterterms"):
        BPHZ(scheme, {XI: Fraction(-8, 5), INT: 2}).evaluate([tree], sample)
    BPHZ(scheme, {XI: Fraction(-8, 5), INT: 2}, taylor="ignore").evaluate([tree], sample)


def test_refuses_a_diagram_that_is_not_series_parallel():
    scheme = Scheme(**_one_dimension("right_in", step="implicit"))
    chain = integral(product(xi(1), integral(product(xi(1), integral(product(xi(1), xi(1)), (0,))), (0,))), (0,))
    with pytest.raises(NotImplementedError, match="series-parallel"):               # one pairing is the graph K4
        BPHZ(scheme, {XI: -3, INT: 2}, taylor="ignore").counterterm(product(xi(1), xi(1), chain))


@pytest.mark.parametrize("spec", ["1d-step-not-invariant", "2d-noise-not-invariant"])
def test_refuses_nested_counterterms_without_translation_invariance(spec):
    package, _, _ = setup(spec, "strongly-singular")
    with pytest.raises(NotImplementedError, match="stationary"):
        package.counterterm(NESTED["I[xi]^2*I[I[xi]^2]"](package.scheme.dim))


def test_refuses_a_field_inside_a_nested_counterterm():
    package, _, _ = setup("1d-right_in-implicit", "strongly-singular")
    inner = integral(product(field("U", (0,)), psi(1), psi(1)), (0,))
    with pytest.raises(NotImplementedError, match="stationary"):
        package.counterterm(product(psi(1), psi(1), inner))


def test_refuses_a_field_dependent_counterterm_without_the_field():
    package = BPHZ(Scheme(**_one_dimension("right_in")), DEGREES["strongly-singular"], taylor="ignore")
    with pytest.raises(NotImplementedError, match="field"):
        package.counterterm(LINEAR["xi*I[U*xi]"](1))
