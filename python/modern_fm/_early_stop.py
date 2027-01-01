"""Shared epoch loops: early stopping (docs/requirements.md) and averaging.

The estimators drive training one epoch at a time through the backend (which
carries AdaGrad accumulator state across calls), evaluating a validation metric
after each epoch and stopping after `patience` epochs without `min_delta`
improvement. Best weights are always restored.
"""

from __future__ import annotations

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_consistent_length, column_or_1d

from ._partial import make_opt_state, make_opt_state_fwfm


class EpochMean:
    """Running mean of the parameters after each epoch, epoch t having weight t
    (docs/optimization_spec.md, "Averaging")."""

    def __init__(self):
        self.epochs = 0
        self.params = None

    def add(self, params):
        self.epochs += 1
        if self.epochs == 1:
            self.params = list(params)
        else:
            c = 2.0 / (self.epochs + 1)
            self.params = [m + c * (p - m) for m, p in zip(self.params, params)]
        return self.params


def fit_epochs(fit, average, *data, row_orders, **kw):
    """`fit(*data, row_orders=...)`, whose last positional argument is the initial
    parameters. With `average`, returns the mean over the epochs, not the last ones."""
    if not average:
        return fit(*data, row_orders=row_orders, **kw)
    *data, params = data
    if not {"state", "adam_state", "ftrl_state"} & kw.keys():
        new_state = make_opt_state_fwfm if len(params) == 4 else make_opt_state
        kw.update(new_state(kw["optimizer"], *params))
    mean, averaged = EpochMean(), params
    for order in row_orders:
        params = fit(*data, params, row_orders=order[None, :], **kw)
        averaged = mean.add(params)
    return averaged


def split_indices(n_rows, validation_fraction, rng):
    """Random (train_idx, val_idx) for an internal holdout split."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError(f"validation_fraction must be in (0, 1), got {validation_fraction}")
    n_val = max(1, int(round(validation_fraction * n_rows)))
    if n_val >= n_rows:
        raise ValueError("validation_fraction leaves no training rows")
    perm = rng.permutation(n_rows)
    return perm[n_val:], perm[:n_val]


def normalize_eval_set(eval_set):
    """Accept (X_val, y_val) or [(X_val, y_val), ...]; return (X_val, y_val)."""
    try:
        item = eval_set[0] if isinstance(eval_set, list) else eval_set
        X_val, y_val = item
    except (IndexError, TypeError, ValueError) as exc:
        raise ValueError("eval_set must be (X_val, y_val) or a list of such tuples") from exc
    return X_val, np.asarray(y_val)


def regression_eval_set(eval_set):
    """Keep prediction and target rows aligned before computing validation loss."""
    X_val, y_val = normalize_eval_set(eval_set)
    y_val = column_or_1d(y_val, warn=True).astype(np.float64, copy=False)
    check_consistent_length(X_val, y_val)
    if y_val.size == 0:
        raise ValueError("eval_set must contain at least one row")
    if not np.isfinite(y_val).all():
        raise ValueError("eval_set contains NaN or infinity")
    return X_val, y_val


def regression_metric(eval_metric, enabled):
    """Validate a fit-only callback. None keeps the default squared loss."""
    if eval_metric is None:
        return None
    if not callable(eval_metric):
        raise ValueError("eval_metric must be callable")
    if not enabled:
        raise ValueError("eval_metric requires eval_set or early_stopping=True")

    def evaluate(y, pred):
        result = np.asarray(eval_metric(y, pred))
        if result.ndim != 0 or result.dtype.kind not in "iuf" or not np.isfinite(result):
            raise ValueError("eval_metric must return a finite real scalar")
        return float(result)

    return evaluate


def classification_eval_set(eval_set, classes):
    """Validate evaluation targets before binary/softmax encoding (2026-09-05, WP6)."""
    X_val, y_val = normalize_eval_set(eval_set)
    y_val = column_or_1d(y_val, warn=True)
    check_consistent_length(X_val, y_val)
    check_classification_targets(y_val)
    if not np.isin(y_val, classes).all():
        raise ValueError(
            "eval_set contains unknown class labels not present in training y "
            f"(classes_={classes.tolist()})"
        )
    return X_val, y_val


def run_epochs(max_iter, patience, min_delta, train_epoch, evaluate, snapshot, averaged=None):
    """Train epoch-by-epoch with patience-based early stopping; restore best.

    - train_epoch(e): advance one epoch in place
    - evaluate(): validation metric, lower is better
    - snapshot(): restorable copy of the current parameters
    - averaged: None, or the list of the current parameters. It then holds their mean
      over the epochs while evaluate() and snapshot() run.

    Returns (best_snapshot, n_iter_run). The first epoch always improves over
    the initial +inf, so best_snapshot is set whenever max_iter >= 1.
    """
    best_metric = np.inf
    best_snapshot = None
    since_improve = 0
    n_iter = 0
    mean = EpochMean()
    for e in range(max_iter):
        train_epoch(e)
        n_iter = e + 1
        if averaged is not None:
            last = list(averaged)
            averaged[:] = mean.add(last)
        metric = evaluate()
        improved = metric < best_metric - min_delta
        if improved:
            best_metric = metric
            best_snapshot = snapshot()
            since_improve = 0
        else:
            since_improve += 1
        if averaged is not None:
            averaged[:] = last  # training goes on from the last parameters
        if not improved and since_improve >= patience:
            break
    return best_snapshot, n_iter
