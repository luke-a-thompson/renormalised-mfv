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

from renormalised_mfv import I, Stabilised, WhiteNoise, from_grid, xi

psi = I(xi)                                     # the solution of the heat equation driven by the noise
trees = [psi, psi**2, I(psi**2)]                # one channel per tree

T = np.linspace(0, 0.5, 51)
X = Y = np.linspace(0, 1, 33)
features = from_grid(trees, T, X, Y, noise=WhiteNoise(9), scale=1.0, solver=Stabilised(5))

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
kpz = [psi, u0, I(psi), I(u0), I(Dx(psi)**2), I(Dx(psi) * Dx(u0)), I(Dx(u0)**2)]
phi4 = [psi, I(psi**2), I(psi**3)]
multiplicative = [psi, xi * psi, I(xi * psi)]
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
from_grid(trees, T, X, noise=..., scale=..., solver=NORS(), boundary="P", ic_boundary=None,
          stencil=None, eps=1.0, kappa="1/100", scaled_input=False, taylor="raise", dtype=torch.float64)
from_grid(trees, T, X, Y, noise=..., scale=..., solver=NORS(), stencil=None, ...)
from_grid(trees, T, X, Y, Z, noise=LatticeNoise(), scale=..., ...)
```

The number of axes sets the dimension. `T` and the spatial axes are uniform 1D arrays.

| Argument | Choices |
|---|---|
| `noise` | `WhiteNoise(J)` (1D, 2D), `KPZNoise(J)` (1D), `LatticeNoise()` (any dimension), or `None` for raw features only. `J` is the generator's truncation: J + 1 modes in 1D, J per axis in 2D. Add `domain=` when the grid is a spatial subsample of the generator's domain. |
| `scale` | The noise amplitude σ: rates are σ (W_n − W_{n−1}) / dt. |
| `solver` | `NORS()`: the discretization of the published NORS runs. `Stabilised(k)`: follow the data's solver, k implicit steps between stored times. `HopfCole(k)` (1D): as `Stabilised`, for log-transformed data. `solver_of("data.mat")` reads it from `data.mat.solver.json`. |
| `boundary` | 1D only: `"P"`, `"D"` or `"N"`. 2D and lattice grids are periodic. |
| `ic_boundary` | 1D only: boundary for the heat flow of `u0`; by default `boundary`. |
| `stencil` | Derivative stencil: `None` (1D backward, 2D centred), or `"backward"` / `"centred"`, the NORS stencils for grids that store both endpoints. |
| `eps` | Diffusion coefficient. |
| `kappa` | Noise degree is −(d+2)/2 − κ. κ > 0 gives counterterms to logarithmically divergent trees (degree 0). `kappa=0` reproduces the 1D NORS graphs. |
| `scaled_input` | `True` when W already includes σ. |
| `taylor` | `"raise"` refuses counterterms that need derivative counterterms; `"ignore"` keeps the leading one. |
| `dtype` | `torch.float64`; `float32` only without a noise law (cast results with `output_dtype` instead). |

Which noise and solver are allowed in which dimension is part of the type, so `KPZNoise` on a 2D grid or
`HopfCole` in 2D are type errors as well as runtime errors.

To write the solver file once per data file:

```python
from renormalised_mfv import solver_of
from renormalised_mfv.mfv.solver import write_solver
write_solver("data.mat", substeps=5)            # or: python -m renormalised_mfv.mfv.solver data.mat 5
features = from_grid(trees, T, X, noise=WhiteNoise(16), scale=0.1, solver=solver_of("data.mat"))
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

When a counterterm involves `u0` or another field, it is computed for the fields of the first renormalized
`build`: use one `features` per initial condition.

## Diagnostics

| Member | Returns |
|---|---|
| `features.names`, `features.index(tree)` | The channels, and the position of one. |
| `features.scheme` | The discrete scheme: `T`, `dt`, `shape`, `basis`, `variance`, ... |
| `features.linear_variance_grid` | `[T, *space]` variance of Ψ = I[ξ] (the Wick constant). |
| `features.linear_variance` | `[T]`, the same for schemes invariant under translation. |
| `features.subtracted_expectations()` | `{tree name: array [T, *space]}` the expectation subtracted at each divergent tree met so far. |
| `features.contraction_constants()` | `{r: [T]}` spatially summed contractions with r ≥ 2 lines. |

## Lower level

`renormalised_mfv.mfv.Features.from_grid(graph, T, X, ...)` and `Features(graph, scheme)` take a graph object
instead of trees: anything with `output_names` and `to_trees(dim)`, such as the NORS graphs of
FNO-is-already-clean. `renormalised_mfv.bphz` holds the trees as tuples, `Scheme` (a linear scheme with a Gaussian
noise law, for custom discretizations) and the BPHZ recursion; `renormalised_mfv.mfv.schemes` the schemes used by
`from_grid`.

In FNO-is-already-clean, `model/mfv` and `model/bphz` are aliases of this package.

## Tests

```bash
uv run pytest
```

`tests/test_api.py` also runs mypy and pyright on `tests/typing/valid.py` and `tests/typing/invalid.py`.
