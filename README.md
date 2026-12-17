# renormalised-mfv

BPHZ renormalization of model feature vectors (MFVs), split out of
[FNO-is-already-clean](https://github.com/EEthanShi/FNO-is-already-clean) (`model/bphz`, `model/mfv`).

- `renormalised_mfv.bphz`: trees, a scheme, exact moments and the BPHZ recursion.
- `renormalised_mfv.mfv`: `Features`, which evaluates the output channels of a graph on a scheme, raw or renormalized.
  The graph (for example `model.NORS.Graph`) stays in the calling project: it supplies `output_names` and `to_trees(dim)`.

```python
from renormalised_mfv.mfv import Features
```

## Install with uv

```toml
[project]
dependencies = ["renormalised-mfv"]

[tool.uv.sources]
renormalised-mfv = { git = "https://github.com/luke-a-thompson/renormalised-mfv", branch = "main" }
```

## Tests

```bash
uv run pytest
```

Tests that need NORS graphs (`test_mfv_*`, `test_bphz_nors.py`) stay in FNO-is-already-clean.
