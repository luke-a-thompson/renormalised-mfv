<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/renormalised-mfv.dark.svg">
    <img src="docs/_static/renormalised-mfv.light.svg" width="480" alt="renormalised-mfv">
  </picture>
</p>

<h2 align="center">BPHZ-renormalised features for neural SPDE solvers</h2>

## Install

```bash
uv add "renormalised-mfv @ git+https://github.com/luke-a-thompson/renormalised-mfv.git@0.1.0"
```

## Quick start

A model feature vector (MFV) has one channel per tree. This example builds raw and renormalised features from the same noise paths on a periodic 2D grid.

```python
import torch
from renormalised_mfv import I, from_grid, xi

psi = I(xi)
trees = [psi, psi**2, psi**3, I(psi**3)]

dt, dx = 0.01, 1 / 16
T = torch.arange(11, dtype=torch.float64) * dt
X = torch.arange(16) * dx
features = from_grid(trees, T, X, X, noise="lattice", scale=1.0)

# Four paths with independent increments of variance dt / dx² per cell.
W = torch.zeros(4, 11, 16, 16, dtype=torch.float64)
W[:, 1:] = torch.randn_like(W[:, 1:]).cumsum(1) * (dt / dx**2)**0.5

mfv = features.build(W)                     # [4, 11, 16, 16, 4]
raw = features.build(W, renormalized=False)
```

BPHZ replaces $\Psi^2$ and $\Psi^3$ by $\Psi^2-C$ and $\Psi^3-3C\Psi$. The package computes $C=\mathbb{E}[\Psi^2]$ exactly for the discrete scheme and noise law. Inspect $C$ with `features.linear_variance_grid` or all subtracted expectations with `features.subtracted_expectations()`.

## Trees

| Expression | Meaning |
|---|---|
| `xi` | Noise |
| `I(t)` | Heat equation with source `t` and zero initial condition |
| `u0` | Heat flow from initial data `U0` |
| `Dx(t)`, `Dy(t)`, `Dz(t)` | Spatial derivatives of integrals or fields |
| `a * b`, `a**n` | Products and powers |
| `Field("v")` | Deterministic field supplied via `fields={"v": path}` |

```python
from renormalised_mfv import Dx, u0

KPZ = [psi, u0, I(Dx(psi)**2)]
PAM = [psi, xi * psi, I(xi * psi)]
```

Use `features.names` to list the channels and `features.index(psi**2)` to find one. Invalid trees such as `xi * xi` and `Dx(xi)` fail both static and runtime checks.

## Grid and noise

`from_grid(trees, T, *axes, ...)` takes uniformly spaced time and spatial axes. **Store each periodic point once.** If the endpoint is repeated, drop it from the axis, `W` and `U0`. Dirichlet and Neumann grids include both endpoints.

Match `noise`, `truncation` and `scale` to the data generator. For Fourier noise, the first renormalised evaluation checks a sample of paths against the declared basis.

| Argument | Options |
|---|---|
| `noise` | `"white"` for Fourier noise in 1D or 2D, `"kpz"` for mollified 1D noise, `"lattice"` for independent cells, or `None` for raw features only |
| `truncation` | Required for `"white"` and `"kpz"`. Use the generator’s J, or a pair in 2D |
| `scale` | Noise amplitude σ. Pass unscaled paths to `build` |
| `solver` | `"nors"` (default), `"stabilised"` or `"hopf-cole"` for log-transformed 1D data |
| `substeps` | Implicit steps between stored times. Required for `"stabilised"` and `"hopf-cole"` only |
| `boundary` | `"periodic"` (default), `"dirichlet"` or `"neumann"` in 1D. Higher dimensions and lattice noise require periodic grids |
| `derivative` | `"backward"` (1D default) or `"centred"` (2D default). Lattice noise does not support derivatives |
| `eps` | Diffusion coefficient, default 1 |
| `kappa` | Sets the noise degree $-(d+2)/2-\kappa$. Defaults to $1/100$ |
| `dtype` | `torch.float64` by default. `torch.float32` requires `noise=None` |

## Evaluation

`W` holds cumulative unit noise of shape `[B, T, *space]` with `W[:, 0] = 0`. Pass `U0` as `[*space]` or `[B, *space]`, or omit it for zero initial data. The output shape is `[B, T, *space, C]`, with channels in tree order.

| Method | Use |
|---|---|
| `features.build(W, U0)` | One differentiable batch on the input device |
| `features.build_batches(W, U0, device="cuda")` | Process chunks without gradients and return a CPU tensor |
| `features.build_from_increments(dW, batch=B, save_every=k)` | Stream increments and save features and cumulative noise every `k` steps |

For a custom discretisation, pass a [`Scheme`](src/renormalised_mfv/bphz/scheme.py) to [`Features`](src/renormalised_mfv/mfv/features.py). See the [built-in schemes](src/renormalised_mfv/mfv/schemes.py) and [tested examples](tests/test_pinned.py).

## Tests

```bash
uv run pytest
```
