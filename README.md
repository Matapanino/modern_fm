# modern_fm

[![PyPI](https://img.shields.io/pypi/v/modern-fm.svg)](https://pypi.org/project/modern-fm/)
[![Python versions](https://img.shields.io/pypi/pyversions/modern-fm.svg)](https://pypi.org/project/modern-fm/)
[![CI](https://github.com/Matapanino/modern_fm/actions/workflows/ci.yml/badge.svg)](https://github.com/Matapanino/modern_fm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![docs](https://img.shields.io/badge/docs-github.io-blue.svg)](https://matapanino.github.io/modern_fm/)

Fast, sklearn-compatible Factorization Machines (FM) and Field-aware
Factorization Machines (FFM) for Python.

**Documentation: <https://matapanino.github.io/modern_fm/>** — install,
quickstart, API reference, math specs.

**Status: v1.0 (stable).** The public API is frozen under the SemVer contract
in `docs/compat_policy.md`. A Rust CPU backend (parity-tested against
pure-NumPy reference implementations) drives sklearn-style estimators —
`FMClassifier`, `FMRegressor`, `FFMClassifier`, `FFMRegressor`,
`FwFMClassifier` and `FwFMRegressor` (Field-weighted FM; each family covers
binary, multiclass softmax and regression) —
with the SGD / AdaGrad / Adam / **FTRL-Proximal** optimizers, **mini-batch**
gradient averaging (`batch_size`), **multi-core training** via `rayon`
(`n_jobs`), early stopping for every cell, `partial_fit`/`warm_start`
streaming, `sample_weight`/`class_weight`, `label_smoothing`, a
`CategoricalEncoder` for categorical and numeric columns, `top_interactions`
model inspection, and
`save_model`/`load_model`. FTRL's L1 (`l1_linear`/`l1_factors`) yields
exact-zero weights. The estimators are scikit-learn
`check_estimator`-compatible (drop into `Pipeline` / `GridSearchCV` /
`CalibratedClassifierCV`), accept pandas / polars DataFrames, and
`load_libffm` / `dump_libffm` read and write the libffm text format. An
optional CUDA backend (`backend="cuda"`) accelerates every prediction and
training cell — FM/FFM/FwFM, binary/regression/multiclass — on NVIDIA GPUs
(compute ≥ 6.0).

## Installation

```bash
pip install modern-fm        # prebuilt wheels for Linux/macOS/Windows, no Rust toolchain needed
```

The Linux wheels are CUDA-ready out of the box: wherever an NVIDIA driver
(CUDA 12+) is present — e.g. Colab/Kaggle GPU runtimes — `backend="cuda"`
just works; on CPU-only machines the same wheel behaves exactly like a CPU
build. macOS/Windows wheels are CPU-only.

To build from source instead (e.g. on a platform without a prebuilt wheel), see
Development below; it requires a Rust toolchain.

## Usage

```python
from modern_fm import FMClassifier, FFMClassifier

model = FMClassifier(
    n_factors=16,
    optimizer="adagrad",
    learning_rate=0.05,
    max_iter=100,
    batch_size=256,        # mini-batch gradient averaging (1 = per-row SGD)
    n_jobs=-1,             # train batches across all CPU cores
    l2_linear=1e-5,
    l2_factors=1e-5,
    random_state=42,
)
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)

# FTRL-Proximal with L1 for sparse linear weights (classic CTR setup)
sparse = FMClassifier(optimizer="ftrl", l1_linear=1.0, batch_size=256, random_state=42)
sparse.fit(X_train, y_train)

ffm = FFMClassifier(n_factors=8, n_jobs=-1, random_state=42)
ffm.fit(X_train, y_train, field_ids=field_ids)
```

### Tables with numeric columns

An FM that is fed a raw number can only learn a straight line from it. Name the numeric
columns and `CategoricalEncoder` spreads each over quantile knots, so that the model
learns a curve per column, and products of curves:

```python
from modern_fm import CategoricalEncoder, FwFMClassifier

encoder = CategoricalEncoder(numeric_features=[0, 1]).fit(X_train)  # columns 0 and 1
model = FwFMClassifier(n_factors=8, average=True, l2_factors=1e-3, random_state=42)
model.fit(
    encoder.transform(X_train), y_train, field_ids=encoder.field_ids_,
    eval_set=(encoder.transform(X_valid), y_valid),
)
proba = model.predict_proba(encoder.transform(X_test))
```

Missing values get a column of their own. `average=True` keeps the mean of the per-epoch
parameters instead of the last ones. It needs more epochs, so raise `max_iter` until
early stopping ends the fit, and compare both on validation data. For a regression target
with a large mean or spread, see `examples/tabular.py`.

### More

`FMRegressor`, multiclass `FMClassifier` (just pass a target with >2 classes),
early stopping (`early_stopping=True` or `eval_set=(X_val, y_val)`), and the
`CategoricalEncoder` are demonstrated in `examples/basic_usage.py`.
`benchmarks/bench_synthetic.py` reports fit time and predict throughput against
the NumPy reference floor.

## Benchmarks

On synthetic CTR data (40k train / 20k test; 16 one-hot categorical fields →
256 features) with *planted pairwise interactions* between field pairs — signal
a linear model cannot represent — FM/FFM recover most of it. `n_jobs=-1` uses all
cores (8 here); absolute numbers vary by machine.

| Model | Test AUC | Fit (s) | Predict (rows/s) |
|---|---:|---:|---:|
| `LogisticRegression` (sklearn) | 0.694 | 0.01 | 73M |
| `FMClassifier` (batch=1) | 0.817 | 0.37 | 8.9M |
| `FMClassifier` (batch=512) | 0.816 | 0.20 | 8.6M |
| `FMClassifier` (batch=512, `n_jobs=-1`) | 0.816 | 0.21 | 14M |
| `FFMClassifier` (batch=512) | 0.846 | 1.35 | 3.0M |
| `FFMClassifier` (batch=512, `n_jobs=-1`) | 0.846 | 0.62 | 10M |

- **Interactions matter**: AUC climbs 0.69 → 0.82 (FM) → 0.85 (FFM) as the model
  captures the pairwise / field-aware structure the linear baseline misses.
- **Mini-batch**: `batch_size=512` trains ~2× faster than per-row SGD at equal AUC.
- **Multi-core**: `n_jobs=-1` halves the FFM fit and speeds up prediction. The FM batches
  here are too small to gain and stay on one thread. The result is the same for any
  `n_jobs`.

Reproduce with `python benchmarks/bench_vs_baseline.py`. `xlearn` is auto-included
if importable, but it does not build on every platform (it failed to build here on
macOS/arm64 + CPython 3.11).

### Real click data (KDD Cup 2012 sample)

On real CTR data — the KDD Cup 2012 track-2 sample from OpenML
(`Click_prediction_small`; 200k impressions subsampled with seed 0, 9
id-categorical fields → 373k one-hot features, 4.4% CTR, stratified 80/20
split) — with libFM-style fixed hyperparameters (AdaGrad, L2 1e-4, built-in
early stopping; not tuned to this benchmark):

| Model | Test AUC | Fit (s) | Predict (krows/s) |
|---|---:|---:|---:|
| `LogisticRegression` (sklearn) | 0.6908 | 1.4 | 44 000 |
| `FMClassifier` (k=8) | 0.6810 | 0.4 | 14 000 |
| `FFMClassifier` (k=4) | 0.6721 | 1.1 | 6 800 |
| `FwFMClassifier` (k=8) | 0.6891 | 0.7 | 12 000 |

Honest read: this 9-field sample is dominated by rare ids (373k features for
160k train rows), so second-order factor models only match — not beat — a
well-regularized linear baseline; `FwFMClassifier` comes closest at a
fraction of LR's predict throughput. The planted-interaction synthetic table
above shows the regime where factor models pull ahead. Machine: macOS arm64
(Apple Silicon), Python 3.12; reproduce with
`python benchmarks/bench_criteo_like.py` (the original Criteo/Avazu samples
are no longer publicly downloadable without credentials, so the bench uses
this real CTR dataset via `fetch_openml` — details in the script docstring).

## Development

Requires Python >= 3.10 and a recent Rust toolchain (1.74+; `rustup update`).

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"   # builds the Rust extension via maturin
.venv/bin/pytest -q
.venv/bin/ruff check .
```

`pip install -e .` compiles `rust/` and installs the extension as
`modern_fm._rust` (maturin mixed layout, config in `pyproject.toml`).
After editing Rust code, re-run `pip install -e .` to rebuild. Rust-only
checks:

```bash
cd rust
PYO3_PYTHON=$PWD/../.venv/bin/python3 cargo test
PYO3_PYTHON=$PWD/../.venv/bin/python3 cargo clippy
```

Without the extension built, the package still works: `modern_fm._backend`
falls back to the pure-NumPy reference implementations, and the parity tests
in `tests/test_rust_parity.py` are skipped.

Design documents live in `docs/` — start with `docs/requirements.md` and
`docs/math_spec.md`. The roadmap is in `docs/roadmap.md`.
