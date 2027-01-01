# examples

- `basic_usage.py` — FM binary/multiclass classification, FM regression with
  early stopping, FFM with the `CategoricalEncoder`, and `save_model`/`load_model`.
- `tabular.py` — numeric and categorical columns of a table with `FwFMRegressor`:
  numeric encoding, parameter averaging, target standardization.
- `calibration.py` — calibrated CTR probabilities via sklearn's
  `CalibratedClassifierCV` (ECE/Brier before vs after + a reliability table).
- `top_interactions.py` — surfacing a planted feature interaction from the
  learned factors with `model.top_interactions(n_top)`.

```bash
.venv/bin/python examples/basic_usage.py
.venv/bin/python examples/tabular.py
.venv/bin/python examples/calibration.py
.venv/bin/python examples/top_interactions.py
```
