# renormalised-mfv

BPHZ renormalization of model feature vectors (MFVs), split out of
[FNO-is-already-clean](https://github.com/EEthanShi/FNO-is-already-clean) (`model/bphz`, `model/mfv`).

- `renormalised_mfv.bphz`: trees, a linear scheme with a Gaussian noise law, exact moments and the BPHZ recursion.
- `renormalised_mfv.mfv`: `Features`, which evaluates the output channels of a graph on a scheme, raw or renormalized,
  and ready-made schemes for the 1D, 2D and lattice generators.

## Install with uv

```toml
[project]
dependencies = ["renormalised-mfv"]

[tool.uv.sources]
renormalised-mfv = { git = "https://github.com/luke-a-thompson/renormalised-mfv", branch = "main" }
```

The repository is private: `uv sync` needs a GitHub login with read access (for example `gh auth setup-git`).
`uv.lock` pins the commit; `uv lock --upgrade-package renormalised-mfv` moves it to the latest `main`.

Requires `torch>=2.1`, `numpy` and `scipy`.

## Quick start

Three features of the 2D stochastic heat equation: Ψ = I[ξ], Ψ² and I[Ψ²]. Ψ² diverges, so its renormalized
value subtracts the expectation E[Ψ²] (the Wick variance) computed exactly on the discrete scheme.

```python
import numpy as np
import torch

from renormalised_mfv.bphz import INT, XI, integral, product, xi
from renormalised_mfv.mfv import Features


class Phi42Graph:
    """Psi = I[xi], its square and I[Psi^2] on a 2D domain."""
    output_names = ("Psi", "Psi^2", "I[Psi^2]")

    def to_trees(self, dim):
        psi = integral(xi(dim), (0,) * dim)
        square = product(psi, psi)
        trees = {"Psi": psi, "Psi^2": square, "I[Psi^2]": integral(square, (0,) * dim)}
        degrees = {XI: "-201/100", INT: 2}          # parabolic degrees in 2+1 dimensions
        return trees, degrees


T = np.linspace(0, 0.5, 51)                         # 51 stored times
X = Y = np.linspace(0, 1, 33)
features = Features.from_grid(Phi42Graph(), T, X, Y, noise_truncation=9, noise_scale=1.0,
                              method="stabilised", substeps=5)

# Cumulative noise W [B, T, X, Y] from the declared law: sin/cos modes per axis, W[:, 0] = 0.
B, dt = 200, T[1] - T[0]
bx, by = features.scheme.basis                      # [modes, points] per axis
z = torch.randn(B, len(T) - 1, len(bx), len(by), dtype=torch.float64) * np.sqrt(dt)
dW = torch.einsum("btjk,jx,ky->btxy", z, bx, by)
W = torch.cat((torch.zeros_like(dW[:, :1]), dW.cumsum(1)), dim=1)

raw = features.build(W, renormalized=False)         # [B, T, X, Y, C], channels in features.names
ren = features.build(W)                             # renormalized
raw[:, -1, ..., 1].mean()                           # ≈ 0.63 up to sampling error: the Wick variance
ren[:, -1, ..., 1].mean()                           # ≈ 0 up to sampling error
features.linear_variance_grid[-1].mean()            # 0.633, the subtracted Wick variance
```

The renormalized mean is zero only when W follows the law the scheme declares. With noise drawn some other way
(for example i.i.d. per grid point), the counterterms subtract the wrong constant.

## The graph

`Features` takes any object that has these attributes:

| Attribute | Required | Meaning |
|---|---|---|
| `output_names` | yes | Ordered output channels. `features.names` and the last axis of every result follow this order. |
| `to_trees(dim)` | yes | Returns `(trees, degrees)`. `trees` maps names to trees (it may also hold intermediate nodes); `degrees` maps `XI`, `INT` and every field name to its degree. |
| `initial_field` | no | Name of the field leaf filled by propagating the initial condition `U0` with the scheme. |
| `external_values` | no | `{field name: path}` for other deterministic fields, used when `build` is not given them. |
| `derivative_mode` | no | Spatial derivative stencil: `1` (backward), `2` (centred endpoint stencil) or `0` (default: the centred difference in 2D, backward in 1D). |
| `default_noise_law` | no | Used when `from_grid` gets `noise_law=None`. |
| `default_ic_boundary` | no | 1D boundary condition for the initial condition when `ic_boundary=None`. |
| `normalize_name` | no | Maps an output name to its key in `trees`. Default `str`. |

In FNO-is-already-clean, the NORS graphs (`model.NORS.parabolic_graph`, `parabolic_graph_2d`, `kpz_graph`,
`phi43_graph`) provide all of these.

### Trees

Trees are nested tuples, built with `renormalised_mfv.bphz`:

| Function | Tree |
|---|---|
| `xi(dim)` | The noise ξ. |
| `integral(tree, d)` | D^d I[tree], the heat kernel applied to `tree`, then the spatial derivative with multi-index `d`, e.g. `(0, 0)` or `(1, 0)`. |
| `product(*trees)` | The product of the trees. |
| `field(name, d)` | D^d of a deterministic field leaf such as the initial condition. |

Degrees may be ints, `Fraction`s or strings like `"-201/100"`. A tree is divergent, and gets a counterterm, if
it has at least two edges at the root, at least one noise and negative degree (`renormalised_mfv.bphz.degree`).

## `Features.from_grid`

```python
Features.from_grid(graph, T, X, Y=None, *other_axes, noise_scale, noise_truncation=None, noise_law=None,
                   eps=1.0, boundary="P", ic_boundary=None, noise_domain_lengths=None, input_scaled=False,
                   taylor="raise", method="nors", substeps=None, hopf_cole=False, dtype=torch.float64)
```

The grids set the dimension: `X` alone is 1D, `X, Y` is 2D, and further axes need `noise_law="lattice"`.

| Parameter | Meaning |
|---|---|
| `T, X, Y, *other_axes` | Uniform 1D arrays of the stored times and of each spatial axis. Spacings `dt`, `dx` are read from them. A 1D periodic grid stores both endpoints; lattice axes hold the distinct points only. |
| `noise_scale` | Required. The noise amplitude σ: rates are ξ_n = σ (W_n − W_{n−1}) / dt. |
| `noise_truncation` | Number of sin/cos noise modes. 1D: J gives J + 1 modes. 2D: modes per axis, an int or a pair. `None` declares no noise law: only `renormalized=False` works. |
| `noise_law` | 1D: `"white"` or `"kpz"` (sin/cos modes with mollifier weights). 2D: `None` or `"white"`. Any dimension: `"lattice"`, one independent noise per cell with variance σ² / (dt · cell volume); no truncation. `None` falls back to `graph.default_noise_law`. |
| `eps` | Diffusion coefficient of the heat operator. |
| `boundary` | 1D: `"P"` (periodic), `"D"` (Dirichlet) or `"N"` (Neumann). 2D and lattice must be `"P"`. |
| `ic_boundary` | 1D boundary used to propagate the initial condition. Defaults to `graph.default_ic_boundary`, else `"D"`. With `method="stabilised"` it must equal `boundary`. |
| `noise_domain_lengths` | Domain length of the noise basis when the grid is a spatial subsample of the generator's: one number in 1D, a pair in 2D. Default: last minus first grid point. |
| `input_scaled` | `True` when W already includes σ (as in the lattice generator). |
| `taylor` | `"raise"` refuses a counterterm that BPHZ would accompany with derivative counterterms (not implemented); `"ignore"` keeps only the leading one. |
| `method` | `"nors"`: the discretization of the published NORS runs, independent of the data's solver (2D: explicit nine-point step). `"stabilised"`: follow the solver of the data, with `substeps` implicit steps between stored times and products read at the previous time. |
| `substeps` | Solver steps between two stored times. Required for `"stabilised"`; ignored for `"nors"`. |
| `hopf_cole` | `"stabilised"` 1D only, with a noise law: the data are the logarithm of a stochastic heat equation, so gradient products use the product rule. |
| `dtype` | `torch.float64` or `torch.float32`. With a noise law use float64 and cast the result with `output_dtype`. |

With `method="nors"` in 2D the explicit step is stable only for `eps · dt / dx²` small; the implicit
`"stabilised"` step has no such limit.

### Solver metadata

For `method="stabilised"`, keep the solver arguments next to the data file in `<file>.solver.json`:

```python
from renormalised_mfv.mfv.solver import read_solver, write_solver

write_solver("data.mat", substeps=5, hopf_cole=False)        # once per data file
features = Features.from_grid(graph, T, X, noise_scale=0.1, noise_truncation=16, noise_law="white",
                              method="stabilised", **read_solver("data.mat"))
```

From the command line: `python -m renormalised_mfv.mfv.solver DATA.mat SUBSTEPS [--hopf-cole]`.

## Evaluating features

All three methods return channels in the order of `features.names`.

**Inputs.** `W` is cumulative noise `[B, T, *space]`, unscaled, with `W[:, 0] = 0`. With `diff=False`, `W` holds
the rates instead (still multiplied by σ unless `input_scaled=True`). `U0` is the initial condition, shared
`[*space]` or per sample `[B, *space]`; `None` means zero. `fields` supplies external field paths as
`{name: path}`, each `[*space]`, `[T, *space]` or `[B, T, *space]`.

### `build(W, U0=None, *, diff=True, renormalized=True, fields=None)`

One batch, on the device of `W`, differentiable. Returns `[B, T, *space, C]` in `features.dtype`.

### `build_batches(W, U0=None, *, batch_size=100, device="cpu", output_dtype=None, diff=True, renormalized=True, fields=None)`

Many samples without gradients: evaluates `batch_size` samples at a time on `device` and collects the result on
the CPU, in `output_dtype` (default `features.dtype`).

```python
mfv = features.build_batches(W, U0, batch_size=64, device="cuda", output_dtype=torch.float32)
```

### `build_from_increments(increments, U0=None, *, batch, save_every=1, device="cpu", arms=("raw", "renormalized"), output_dtype=None)`

Streams the noise for paths too long to hold in memory. `increments` yields T − 1 unscaled increments
`[batch, *space]`; only the integral states and every `save_every`-th frame are kept (`save_every` must divide
T − 1). Returns `({arm: [batch, saved, *space, C]}, W [batch, saved, *space])` with
`saved = 1 + (T − 1) / save_every`.

Not available with `hopf_cole=True`, with external fields other than the initial condition, or when the
counterterms depend on the fields.

### Counterterms and initial conditions

When a counterterm involves a field (such as the initial condition), it is computed for the field paths of the
first renormalized `build` and kept. Build a new `Features` for each different initial condition.

## Diagnostics

| Member | Returns |
|---|---|
| `features.names` | The output channels. |
| `features.scheme` | The `Scheme`: `T`, `dt`, `shape`, `basis`, `variance`, ... |
| `features.noise_order(name)` | Number of noises in the tree of a channel. |
| `features.linear_variance` | `[T]` variance of Ψ = I[ξ], for schemes invariant under translation. |
| `features.linear_variance_grid` | `[T, *space]` variance of Ψ at every point, for any scheme with a noise law. |
| `features.contraction_constants()` | `{r: [T]}` spatially summed contractions with r ≥ 2 lines. |
| `features.subtracted_expectations()` | `{label: array [T, *space]}` the expectation subtracted at every divergent tree met so far, labelled by its graph node. |

## Custom schemes

To use another discretization, build a `renormalised_mfv.bphz.Scheme` and pass it directly:

```python
from renormalised_mfv.bphz import Scheme
from renormalised_mfv.mfv import Features

scheme = Scheme(times=len(T), dt=dt, shape=(n,), step=step, source="left",
                basis=[basis], variance=variance, noise_scale=sigma)
features = Features(graph, scheme, input_scaled=False, taylor="raise", product_rule=False, eps=1.0,
                    dtype=torch.float64)
```

`step` applies the one-step propagator to `[..., *shape]`; `source` (`"right_in"`, `"right_out"` or `"left"`)
fixes where the source enters the heat integral; `variance[n] · BᵀB` is the covariance of the rates at time
slice n, with one `[modes, points]` basis per axis (or `spectrum=` on a periodic grid). See the `Scheme`
docstring for `derivative`, `initial_step`, `inject`, `duplicate` and `derivative_mode`.

`renormalised_mfv.mfv.schemes` builds the schemes `from_grid` uses (`scheme_1d`, `scheme_2d`, `scheme_lattice`)
and their parts (`parabolic_matrix_1d`, `implicit_heat_steps`, `sincos_basis`).

## Use from FNO-is-already-clean

`model/mfv` and `model/bphz` there are aliases of this package, so `from model.mfv import Features` and
`python -m model.mfv.solver` keep working.

## Tests

```bash
uv run pytest
```

Tests that need NORS graphs (`test_mfv_*`, `test_bphz_nors.py`) stay in FNO-is-already-clean.
