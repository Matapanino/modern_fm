"""The part of `fit` that the three regressors share."""

import numpy as np

from .losses import squared_loss


def fit_regression(model, X, y, sample_weight, eval_val, metric):
    """Fit `y`, or with `standardize_target` its standardized values.

    The score is linear in (w0, w) and quadratic in V, so the parameters take the mean
    and the scale of the target back in, and `predict` needs neither. Metrics always
    see the original unit."""
    mean, scale = 0.0, 1.0
    if model.standardize_target:
        if model.warm_start:
            raise ValueError("warm_start does not support standardize_target=True")
        mean = np.average(y, weights=sample_weight)
        scale = float(np.sqrt(np.average((y - mean) ** 2, weights=sample_weight))) or 1.0
        y = (y - mean) / scale
        score = metric or squared_loss

        def metric(y_true, pred):
            return score(mean + scale * y_true, mean + scale * pred)

        if eval_val is not None:
            eval_val = eval_val[0], (eval_val[1] - mean) / scale
    if model.early_stopping or eval_val is not None:
        model._fit_es(X, y, y, "squared", sample_weight, eval_val, eval_metric=metric)
    else:
        model._fit_core(X, y, "squared", sample_weight=sample_weight)
    if model.standardize_target:
        model.w0_ = float(mean + scale * model.w0_)
        model.w_ *= scale
        model.V_ *= np.sqrt(scale)
    return model
