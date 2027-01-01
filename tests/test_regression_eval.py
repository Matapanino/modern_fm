"""Validation labels must pair one-to-one with the predictions at every epoch."""

import pickle

import numpy as np
import pytest
from modern_fm import FFMRegressor, FMRegressor, FwFMRegressor
from modern_fm import _early_stop as es
from sklearn.exceptions import DataConversionWarning

X = np.arange(12, dtype=float).reshape(6, 2) / 12
Y = np.arange(6, dtype=float)
MODELS = [
    (FMRegressor, {}),
    (FFMRegressor, {"field_ids": [0, 1]}),
    (FwFMRegressor, {"field_ids": [0, 1]}),
]


def test_column_targets():
    for wrap in (lambda pair: pair, lambda pair: [pair]):
        with pytest.warns(DataConversionWarning):
            x, y = es.regression_eval_set(wrap((X, Y[:, None])))
        assert x is X
        np.testing.assert_array_equal(y, Y)


@pytest.mark.parametrize("y", [Y[:1], np.c_[Y, Y], Y * np.nan, np.full(6, np.inf)])
def test_bad_targets(y):
    with pytest.raises(ValueError):
        es.regression_eval_set((X, y))


@pytest.mark.parametrize("result", [np.inf, np.nan, "1", [1.0], 1j, None, True])
def test_bad_metric_results(result):
    metric = es.regression_metric(lambda y, p: result, True)
    with pytest.raises(ValueError, match="finite real scalar"):
        metric(Y, Y)


def test_metric_contract():
    assert es.regression_metric(None, False) is None
    with pytest.raises(ValueError, match="callable"):
        es.regression_metric(2, True)
    with pytest.raises(ValueError, match="eval_set"):
        es.regression_metric(np.dot, False)
    metric = es.regression_metric(lambda y, p: np.mean(y - p), True)
    assert metric(Y, Y - 1) == 1


@pytest.mark.parametrize("model,kwargs", MODELS)
@pytest.mark.parametrize("external", [True, False])
def test_training_best_epoch(model, kwargs, external):
    values = iter([0.1, 0.2, 0.3])

    def metric(y, p):
        assert y.shape == p.shape == ((6,) if external else (2,))
        return next(values)

    args = dict(random_state=42, early_stopping=True, validation_fraction=1 / 3, patience=2)
    val = {"eval_set": (X, Y)} if external else {}
    expected = model(max_iter=1, **args).fit(X, Y, **kwargs, **val).predict(X)
    trained = model(max_iter=5, **args).fit(X, Y, eval_metric=metric, **kwargs, **val)
    assert trained.n_iter_ == 3
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(trained)).predict(X), expected)


@pytest.mark.parametrize("model,kwargs", MODELS)
def test_training_column_parity(model, kwargs):
    args = dict(max_iter=5, random_state=42, patience=2)
    flat = model(**args).fit(X, Y, eval_set=(X, Y), **kwargs)
    with pytest.warns(DataConversionWarning):
        col = model(**args).fit(X, Y, eval_set=[(X, Y[:, None])], **kwargs)
    np.testing.assert_array_equal(flat.predict(X), col.predict(X))
    assert flat.n_iter_ == col.n_iter_


@pytest.mark.parametrize("val", [[], (X[:0], Y[:0])])
def test_empty_eval_set(val):
    with pytest.raises(ValueError, match="eval_set"):
        es.regression_eval_set(val)


def test_isolate_warm_state():
    from modern_fm._partial import warm_resume

    reg = FMRegressor(warm_start=True)
    reg.w0_, reg.w_, reg.V_ = 1.0, np.ones(2), np.ones((2, 2))
    reg._opt_state = {"state": [0.0, np.zeros(2), np.zeros((2, 2))]}
    _, opt = warm_resume(reg, isolated=True)
    opt["state"][1][:] = 3
    np.testing.assert_array_equal(reg._opt_state["state"][1], 0)


@pytest.mark.parametrize("model,kwargs", MODELS)
def test_training_warm_metric(model, kwargs):
    from copy import deepcopy

    reg = model(max_iter=3, random_state=7, optimizer="adam", warm_start=True)
    reg.fit(X, Y, **kwargs).fit(X, Y, **kwargs)
    clean = deepcopy(reg)
    with pytest.raises(ValueError, match="finite real scalar"):
        reg.fit(X, Y, eval_set=(X, Y), eval_metric=lambda y, p: np.nan, **kwargs)
    clean.set_params(max_iter=1).fit(X, Y, eval_set=(X, Y), **kwargs)
    reg.fit(X, Y, eval_set=(X, Y), eval_metric=lambda y, p: 0.0, **kwargs)
    np.testing.assert_allclose(reg.predict(X), clean.predict(X))
    reg.set_params(max_iter=1).fit(X, Y, **kwargs)
    clean.fit(X, Y, **kwargs)
    np.testing.assert_allclose(reg.predict(X), clean.predict(X))


@pytest.mark.parametrize("model,kwargs", MODELS)
def test_training_equivalent_validation_losses(model, kwargs):
    from copy import deepcopy

    def half_mse(y, p):
        return 0.5 * np.mean((p - y) ** 2)

    reg = model(
        max_iter=4, patience=2, min_delta=1e6, random_state=14, optimizer="adam", warm_start=True
    )
    reg.fit(X, Y, **kwargs)
    other = deepcopy(reg)
    reg.fit(X, Y, eval_set=(X, Y), **kwargs)
    other.fit(X, Y, eval_set=(X, Y), eval_metric=half_mse, **kwargs)
    assert reg.n_iter_ == other.n_iter_ == 3
    np.testing.assert_array_equal(reg.predict(X), other.predict(X))
    reg.fit(X, Y, **kwargs)
    other.fit(X, Y, **kwargs)
    np.testing.assert_array_equal(reg.predict(X), other.predict(X))


@pytest.mark.parametrize("model,kwargs", MODELS)
def test_training_reordered_validation_columns(model, kwargs):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(X, columns=["a", "b"])
    with pytest.raises(ValueError, match="feature names"):
        model(max_iter=1).fit(frame, Y, eval_set=(frame[["b", "a"]], Y), **kwargs)
