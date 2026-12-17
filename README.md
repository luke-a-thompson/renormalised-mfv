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

## Usage

Write the trees, bind them to the grid and noise of the data, and evaluate them on the noise paths:

```python
from renormalised_mfv import I, from_grid, u0, xi

psi = I(xi)                                     # the heat equation driven by the noise
trees = [psi, u0, psi**2, psi**3, I(psi**3)]    # one channel per tree

# T [nt], X [nx], Y [ny]: the grid of the data, each periodic point once. W [N, nt, nx, ny]: its unit noise
# paths, W[:, 0] = 0. U0 [N, nx, ny]: its initial conditions. sigma, truncation, substeps: those of its generator.
features = from_grid(trees, T, X, Y, noise="white", truncation=9, scale=sigma, solver="stabilised", substeps=5)

mfv = features.build_batches(W, U0, device="cuda")      # [N, nt, nx, ny, 5], renormalized, on the CPU
raw = features.build_batches(W, U0, renormalized=False)
```

The counterterms are the exact expectations of the divergent trees under the generator's noise on the discrete
scheme, so `noise`, `truncation` and `scale` must match the data: the first renormalized `build` checks that W
lies in the span of the declared noise and says what to change if it does not. In 2D, Ψ² and Ψ³ diverge: `mfv` holds
Ψ² − E[Ψ²] and Ψ³ − 3 E[Ψ²] Ψ. In 1D these trees are finite and `mfv` equals `raw`.

Other grids:

```python
from_grid(trees, T, X, noise="white", truncation=32, scale=sigma)                             # 1D, NORS scheme
from_grid(trees, T, X, Y, Z, noise="lattice", scale=sigma, solver="stabilised", substeps=5)   # 3D lattice
```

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
PHI4 = [psi, psi**2, psi**3, I(psi**3), I(psi**2) * psi]
KPZ = [psi, I(Dx(psi)**2)]
PAM = [psi, xi * psi, I(xi * psi)]
```

`str(tree)` names a tree, e.g. `I[(Dx I[xi])^2]`; `features.names` lists the channels and `features.index(tree)`
finds one. What is not a tree (`xi * xi`, `Dx(xi)`, `Dx(psi**2)`) is an error in the type checker and when run.

## `from_grid(trees, T, *axes, ...)`

The number of spatial axes sets the dimension. All axes are uniform 1D arrays.

**A periodic axis is a ring of the points you pass: do not repeat the first point at the end.** The heat step and
the derivatives wrap over the stored points, and the noise has the period of the ring, points × spacing. If the
data stores both endpoints, pass `X[:-1]`, `W[..., :-1]` and `U0[..., :-1]`. Dirichlet and Neumann grids store
both endpoints.

| Argument | Choices |
|---|---|
| `noise` | Required. `"white"` (1D, 2D): sin/cos noise, as `WN_space_time`. `"kpz"` (1D): the same with the mollifier weights of `WN_space_time_KPZ`. `"lattice"` (any dimension): one independent value per grid cell. `None`: raw features only. |
| `truncation` | `"white"` and `"kpz"`, required: the generator's J (an int, or a pair in 2D). |
| `scale` | Required: the noise amplitude σ. W is unit noise. |
| `solver` | `"nors"` (default): the discretization of the NORS feature layers. `"stabilised"`: the data's solver. `"hopf-cole"` (1D): as `"stabilised"`, for log-transformed data. |
| `substeps` | `"stabilised"` and `"hopf-cole"`, required: implicit steps between stored times. |
| `boundary` | 1D: `"periodic"` (default), `"dirichlet"` or `"neumann"`. 2D and lattice grids are periodic. |
| `period` | `"white"` and `"kpz"`: the period of the generator's noise when it is not that of the grid, for example when the generator built its noise on a grid with both endpoints but its solver wraps over all of them. |
| `stencil` | Derivative stencil: `"backward"` (1D default) or `"centred"` (2D default). |
| `eps` | Diffusion coefficient, 1 by default. |
| `taylor` | `"raise"` (default) refuses counterterms that need derivative counterterms; `"ignore"` keeps the leading one. |
| `dtype` | `torch.float64`; `float32` only without a noise law. |

Misuse (`"kpz"` in 2D, a missing `truncation`, a `boundary` in 2D, `substeps` with `"nors"`) is a type error
where the types can tell and always a runtime error that says what to change.

`solver` and `substeps` can be stored once beside a data file and read back:

```python
from renormalised_mfv import solver_of
from renormalised_mfv.mfv.solver import write_solver

write_solver("data.mat", substeps=5)            # or: python -m renormalised_mfv.mfv.solver data.mat 5
from_grid(trees, T, X, noise="white", truncation=32, scale=sigma, **solver_of("data.mat"))
```

## Evaluating

`W` is cumulative unit noise `[B, T, *space]` with `W[:, 0] = 0`. `U0` is `[*space]` or `[B, *space]`; `None`
means zero. Results are `[B, T, *space, C]`, channels in the order of the trees.

| Method | Use |
|---|---|
| `build(W, U0=None, *, renormalized=True, fields=None)` | One batch, on W's device, differentiable. |
| `build_batches(W, U0=None, *, batch_size=100, device="cpu", ...)` | Many samples without gradients: chunks on `device`, result on the CPU. |
| `build_from_increments(increments, U0=None, *, batch, save_every=1, ...)` | Streams T − 1 increments `[batch, *space]` for long paths, keeping every `save_every`-th frame. Returns `({arm: values}, W)`. |

When a counterterm depends on a field (the expectation of a tree with `u0` or a `Field` inside it), the
renormalized `build` says so. Fix the field first, once per initial condition:

```python
features.condition_on(U0).build(W)              # or condition_on(fields={"v": path})
```

| Diagnostic | Returns |
|---|---|
| `features.scheme` | The discrete scheme: `T`, `dt`, `shape`, `basis`, `variance`, ... |
| `features.linear_variance_grid` | `[T, *space]`, the variance of Ψ = I[ξ]. |
| `features.subtracted_expectations()` | `{tree name: [T, *space]}`, the expectation subtracted at each divergent tree met so far. |

## A scheme of your own

`from_grid` makes a `Scheme` and hands it to `Features`. For another discretization, do the same by hand:

```python
from fractions import Fraction
from renormalised_mfv import Features
from renormalised_mfv.bphz import Scheme

scheme = Scheme(times=..., dt=..., shape=..., step=..., source="left", variance=..., spectrum=...)
features = Features(trees, scheme, noise_degree=Fraction(-3, 2), scale=sigma)
```

The schemes of `from_grid` are `scheme_1d`, `scheme_2d` and `scheme_lattice` in `renormalised_mfv.mfv.schemes`;
`renormalised_mfv.bphz` holds the trees as tuples, the exact moments and the BPHZ recursion.

## Tests

```bash
uv run pytest
```

`tests/test_pinned.py` compares `from_grid` end to end with stored values, for both solvers in every dimension;
after an intended numerical change, `uv run python tests/test_pinned.py` stores them again.
`tests/test_api.py` also runs mypy and pyright on `tests/typing/valid.py` and `tests/typing/invalid.py`.
