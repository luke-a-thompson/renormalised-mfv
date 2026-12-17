# renormalised-mfv

BPHZ-renormalized model feature vectors (MFVs) for neural SPDE solvers, split out of
[FNO-is-already-clean](https://github.com/EEthanShi/FNO-is-already-clean) (`model/bphz`, `model/mfv`).

## Install with uv

```toml
[project]
dependencies = ["renormalised-mfv"]

[tool.uv.sources]
renormalised-mfv = { git = "https://github.com/luke-a-thompson/renormalised-mfv", branch = "main" }
```

The repository is private: `uv sync` needs a GitHub login with read access (for example `gh auth setup-git`).
`uv.lock` pins the commit; `uv lock --upgrade-package renormalised-mfv` moves it to the latest `main`.

## Quick start

An MFV is a list of trees. Write them, bind them to a grid, and evaluate them on noise:

```python
import numpy as np
import torch

from renormalised_mfv import I, from_grid, xi

psi = I(xi)                                     # the solution of the heat equation driven by the noise
trees = [psi, psi**2, I(psi**2)]                # one channel per tree

T = np.linspace(0, 0.5, 51)
X = Y = np.linspace(0, 1, 33)
features = from_grid(trees, T, X, Y, noise="white", truncation=9, scale=1.0, solver="stabilised", substeps=5)

# Cumulative noise W [B, T, X, Y] with W[:, 0] = 0, drawn here from the law the scheme declares.
bx, by = features.scheme.basis
z = torch.randn(200, len(T) - 1, len(bx), len(by), dtype=torch.float64) * np.sqrt(T[1] - T[0])
dW = torch.einsum("btjk,jx,ky->btxy", z, bx, by)
W = torch.cat((torch.zeros_like(dW[:, :1]), dW.cumsum(1)), dim=1)

mfv = features.build(W)                         # [B, T, X, Y, 3], renormalized
raw = features.build(W, renormalized=False)
mfv[:, -1, ..., features.index(psi**2)].mean()  # ≈ 0 up to sampling error
raw[:, -1, ..., features.index(psi**2)].mean()  # ≈ 0.63 up to sampling error: the Wick variance
```

Ψ² diverges, so its renormalized value subtracts E[Ψ²], computed exactly on the discrete scheme. This is zero on
average only when W follows the law the scheme declares.

## Trees

| Write | Means |
|---|---|
| `xi` | The noise ξ. |
| `I(t)` | The solution of the heat equation with source `t` and zero initial condition. |
| `u0` | The initial condition, carried by the heat flow. Pass it to `build(W, U0)`. |
| `Dx(t)`, `Dy(t)`, `Dz(t)` | Spatial derivatives of `I(...)` or of a field. |
| `a * b`, `a**n` | Products and powers. |
| `Field("v")` | Another deterministic field, passed to `build(..., fields={"v": path})`. |

```python
psi = I(xi)

PHI43 = [psi, psi**2, psi**3, I(psi**3), I(psi**2) * psi]
RD = [psi, u0, I(psi), I(psi**2), I(psi**3)]
KPZ = [psi, I(Dx(psi)**2)]
PAM = [psi, xi * psi, I(xi * psi)]

from_grid(PHI43, T, X, Y, Z, noise="lattice", scale=1.0, solver="stabilised", substeps=5)
from_grid(RD, T, X, noise="white", truncation=16, scale=0.1, boundary="dirichlet", kappa=0)
from_grid(KPZ, T, X, noise="kpz", truncation=16, scale=0.1, solver="hopf-cole", substeps=1, stencil="centred",
          kappa=0)
from_grid(PAM, T, X, noise="white", truncation=16, scale=0.1, kappa=0)
```

Each tree is named by `str(tree)`, e.g. `I[(Dx I[xi])^2]`; `features.names` lists the channels and
`features.index(tree)` finds one.

What is not a tree is an error, both in the type checker (mypy, pyright) and when run:

```python
xi * xi          # TypeError: xi * xi is not a tree: a product holds at most one xi. ...
xi**2            # TypeError: xi**2 is not a tree: a product holds at most one xi. Use I(xi)**2.
Dx(xi)           # TypeError: Dx(xi): only I(...) and fields can be differentiated, not the noise. Use Dx(I(xi)).
Dx(psi**2)       # TypeError: Dx(I[xi]^2): only I(...) and fields can be differentiated, not a product. ...
```

## `from_grid`

```python
from_grid(trees, T, X, noise=..., truncation=..., domain=None, scale=..., solver="nors", substeps=None,
          boundary="periodic", ic_boundary=None, stencil=None, eps=1.0, kappa="1/100", scaled_input=False,
          taylor="raise", dtype=torch.float64)
from_grid(trees, T, X, Y, noise=..., truncation=..., scale=..., solver="nors", stencil=None, ...)
from_grid(trees, T, X, Y, Z, noise="lattice", scale=..., ...)
```

The number of axes sets the dimension. `T` and the spatial axes are uniform 1D arrays.

| Argument | Choices |
|---|---|
| `noise` | The law of the noise, which the counterterms are computed from: it must match the data generator. `"white"` (1D, 2D): sin/cos noise, as `WN_space_time`. `"kpz"` (1D): the same with the mollifier weights of `WN_space_time_KPZ`. `"lattice"` (any dimension): one independent value per grid cell. `None`: raw features only. |
| `truncation` | `"white"` and `"kpz"` only, required: the generator's J, J + 1 modes in 1D, J per axis in 2D (an int or a pair). |
| `domain` | `"white"` and `"kpz"` only: the generator's domain length when the grid is a spatial subsample of it. |
| `scale` | The noise amplitude σ: rates are σ (W_n − W_{n−1}) / dt. |
| `solver` | `"nors"`: the discretization of the published NORS runs. `"stabilised"`: follow the data's solver. `"hopf-cole"` (1D): as `"stabilised"`, for log-transformed data. |
| `substeps` | `"stabilised"` and `"hopf-cole"` only, required: implicit steps between stored times. `**solver_of("data.mat")` gives `solver` and `substeps` from `data.mat.solver.json`. |
| `boundary` | 1D only: `"periodic"`, `"dirichlet"` or `"neumann"`. 2D and lattice grids are periodic. |
| `ic_boundary` | 1D, `"nors"` only: boundary for the heat flow of `u0`; by default `boundary`. |
| `stencil` | Derivative stencil: `None` (1D backward, 2D centred), or `"backward"` / `"centred"`, the NORS stencils for grids that store both endpoints. |
| `eps` | Diffusion coefficient. |
| `kappa` | Noise degree is −(d+2)/2 − κ. κ > 0 gives counterterms to logarithmically divergent trees (degree 0). `kappa=0` reproduces the 1D NORS graphs. |
| `scaled_input` | `True` when W already includes σ. |
| `taylor` | `"raise"` refuses counterterms that need derivative counterterms; `"ignore"` keeps the leading one. |
| `dtype` | `torch.float64`; `float32` only without a noise law (cast results with `output_dtype` instead). |

The overloads follow the dimension and the noise, so `noise="kpz"` in 2D, a missing `truncation`, a `truncation`
for `"lattice"` or a `boundary` in 2D are type errors. Every misuse is also a runtime error that says what to
change, including the ones only known at run time: `substeps` with `"nors"`, `"hopf-cole"` in 2D.

To write the solver file once per data file:

```python
from renormalised_mfv import solver_of
from renormalised_mfv.mfv.solver import write_solver
write_solver("data.mat", substeps=5)            # or: python -m renormalised_mfv.mfv.solver data.mat 5
features = from_grid(trees, T, X, noise="white", truncation=16, scale=0.1, **solver_of("data.mat"))
```

## Evaluating

`W` is cumulative noise `[B, T, *space]`, unscaled, with `W[:, 0] = 0` (`diff=False`: W holds rates instead).
`U0` is the initial condition, `[*space]` or `[B, *space]`; `None` means zero. Results are `[B, T, *space, C]`
with channels in the order of the trees.

| Method | Use |
|---|---|
| `build(W, U0=None, *, renormalized=True, diff=True, fields=None)` | One batch, on W's device, differentiable. |
| `build_batches(W, U0=None, *, batch_size=100, device="cpu", output_dtype=None, ...)` | Many samples, no gradients: chunks on `device`, result on CPU. |
| `build_from_increments(increments, U0=None, *, batch, save_every=1, device="cpu", arms=("raw", "renormalized"))` | Streams T − 1 increments `[batch, *space]` for long paths; keeps every `save_every`-th frame. Returns `({arm: values}, W)`. |

Most counterterms are numbers that do not involve the fields. When one does (the expectation of a tree with `u0`
or another field inside it), the renormalized `build` says so, and the fields have to be fixed first:

```python
fixed = features.condition_on(U0)               # or condition_on(fields={"v": path})
fixed.build(W)                                  # uses U0; `features` itself is unchanged
```

`condition_on` returns new features for that initial condition, so use one per initial condition.

## Diagnostics

| Member | Returns |
|---|---|
| `features.names`, `features.index(tree)` | The channels, and the position of one. |
| `features.scheme` | The discrete scheme: `T`, `dt`, `shape`, `basis`, `variance`, ... |
| `features.linear_variance_grid` | `[T, *space]` variance of Ψ = I[ξ] (the Wick constant). |
| `features.linear_variance` | `[T]`, the same for schemes invariant under translation. |
| `features.noise_order(tree)` | The number of noises in a channel. |
| `features.subtracted_expectations()` | `{tree name: array [T, *space]}` the expectation subtracted at each divergent tree met so far. |
| `features.contraction_constants()` | `{r: [T]}` spatially summed contractions with r ≥ 2 lines. |

## Lower level

`from_grid` makes a scheme and hands it to `Features`. For a discretization of your own, do the same by hand:

```python
from fractions import Fraction
from renormalised_mfv import Features
from renormalised_mfv.bphz import Scheme

scheme = Scheme(times=..., dt=..., shape=..., step=..., source="left", variance=..., spectrum=...)
features = Features(trees, scheme, noise_degree=Fraction(-3, 2), scale=1.0)
```

| Module | Holds |
|---|---|
| `renormalised_mfv.bphz` | Trees as nested tuples (`tree.edges` of a typed tree), `Scheme` (a linear scheme with a Gaussian noise law), the exact moments and the BPHZ recursion. |
| `renormalised_mfv.mfv.schemes` | `scheme_1d`, `scheme_2d` and `scheme_lattice`, the schemes of `from_grid` for both solvers. |
| `renormalised_mfv.mfv.features` | `Features`. |

## Tests

```bash
uv run pytest
```

`tests/test_pinned.py` compares `from_grid` end to end with stored values, for both solvers in every dimension;
after an intended numerical change, `uv run python tests/test_pinned.py` stores them again.
`tests/test_api.py` also runs mypy and pyright on `tests/typing/valid.py` and `tests/typing/invalid.py`.
