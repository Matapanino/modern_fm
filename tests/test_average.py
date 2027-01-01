"""`average=True` keeps the mean of the per-epoch parameters, epoch t with weight t."""

import numpy as np
import pytest
from modern_fm import (
    FFMClassifier,
    FFMRegressor,
    FMClassifier,
    FMRegressor,
    FwFMClassifier,
    FwFMRegressor,
)
from modern_fm.losses import logistic_loss, softmax_loss, squared_loss

CASES = [
    (FMClassifier, 2), (FMClassifier, 3), (FMRegressor, 0), (FFMClassifier, 2),
    (FFMClassifier, 3), (FFMRegressor, 0), (FwFMClassifier, 2), (FwFMClassifier, 3),
    (FwFMRegressor, 0),
]
EPOCHS = 4


def _data(n_classes, n=120, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    s = X[:, 0] * X[:, 3] + 0.5 * X[:, 1] + noise * rng.normal(size=n)
    return X, s if n_classes == 0 else np.digitize(s, np.quantile(s, [0.5, 0.8][: n_classes - 1]))


def _fit(cls, X, y, max_iter=EPOCHS, fit_kw=(), **kw):
    model = cls(n_factors=3, max_iter=max_iter, random_state=0, dtype="float64", **kw)
    fields = {} if cls in (FMClassifier, FMRegressor) else {"field_ids": [0, 0, 1, 1, 2, 2]}
    return model.fit(X, y, **fields, **dict(fit_kw))


def _params(model):
    return [np.asarray(getattr(model, a)) for a in ("w0_", "w_", "V_", "r_") if hasattr(model, a)]


def _expected(cls, X, y, epochs, **kw):
    """By hand from the fits that stop after 1, 2, ... epochs (the epoch orders are a prefix)."""
    runs = [_params(_fit(cls, X, y, max_iter=e, **kw)) for e in range(1, epochs + 1)]
    weights = np.arange(1.0, epochs + 1)
    return [np.tensordot(weights / weights.sum(), np.stack(p), axes=1) for p in zip(*runs)]


@pytest.mark.parametrize("optimizer", ["adagrad", "adam", "ftrl", "sgd"])
@pytest.mark.parametrize("cls,n_classes", CASES)
def test_mean_of_the_epochs(cls, n_classes, optimizer):
    X, y = _data(n_classes)
    got = _params(_fit(cls, X, y, average=True, optimizer=optimizer))
    for g, e in zip(got, _expected(cls, X, y, EPOCHS, optimizer=optimizer)):
        np.testing.assert_allclose(g, e, rtol=1e-9, atol=1e-12)


def _loss(cls, n_classes, X, y, params):
    """Validation loss of hand-made parameters."""
    probe = _fit(cls, *_data(n_classes), max_iter=1)
    for name, value in zip(("w0_", "w_", "V_", "r_"), params):
        setattr(probe, name, value if value.ndim else float(value))
    if n_classes == 0:
        return squared_loss(y, probe.predict(X))
    return (logistic_loss if n_classes == 2 else softmax_loss)(y, probe.decision_function(X))


@pytest.mark.parametrize("cls,n_classes", CASES)
def test_early_stopping_evaluates_and_restores_the_mean(cls, n_classes):
    X, y = _data(n_classes, n=40, noise=2.0)  # overfits after a few epochs
    Xv, yv = _data(n_classes, seed=1, noise=2.0)
    kw = dict(learning_rate=0.3)
    epochs, patience = 30, 2
    model = _fit(
        cls, X, y, max_iter=epochs, average=True, patience=patience,
        fit_kw={"eval_set": (Xv, yv)}, **kw,
    )
    means = [_expected(cls, X, y, e, **kw) for e in range(1, epochs + 1)]
    losses = [_loss(cls, n_classes, Xv, yv, p) for p in means]
    best = 0
    while min(losses[best + 1 : best + 1 + patience], default=np.inf) < losses[best]:
        best += 1 + int(losses[best + 1] >= losses[best])
    assert model.n_iter_ == best + 1 + patience < epochs
    for got, mean in zip(_params(model), means[best]):
        np.testing.assert_allclose(got, mean, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("cls,n_classes", CASES)
def test_off_by_default(cls, n_classes):
    X, y = _data(n_classes)
    for g, e in zip(_params(_fit(cls, X, y)), _params(_fit(cls, X, y, average=False))):
        np.testing.assert_array_equal(g, e)


@pytest.mark.parametrize("cls,n_classes", CASES)
def test_partial_fit_rejects_it(cls, n_classes):
    X, y = _data(n_classes)
    kw = {"classes": np.unique(y)} if n_classes else {}
    with pytest.raises(ValueError, match="average"):
        cls(average=True).partial_fit(X, y, **kw)
