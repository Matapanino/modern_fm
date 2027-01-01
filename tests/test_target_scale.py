"""`standardize_target=True`: train on the standardized target, predict in its own unit."""

import numpy as np
import pytest
from modern_fm import FFMRegressor, FMRegressor, FwFMRegressor

REGRESSORS = [FMRegressor, FFMRegressor, FwFMRegressor]
MEAN, SCALE = 1500.0, 580.0


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = X[:, 0] * X[:, 2] + X[:, 1] + 0.1 * rng.normal(size=n)
    return X, y


def _model(cls, **kw):
    kw = dict(n_factors=4, max_iter=8, random_state=0, dtype="float64") | kw
    return cls(**kw)


@pytest.mark.parametrize("optimizer", ["adagrad", "adam"])
@pytest.mark.parametrize("early_stopping", [False, True])
@pytest.mark.parametrize("cls", REGRESSORS)
def test_same_as_scaling_by_hand(cls, early_stopping, optimizer):
    X, y = _data()
    y = MEAN + SCALE * y
    kw = dict(early_stopping=early_stopping, optimizer=optimizer)
    weight = np.random.default_rng(1).uniform(0.5, 2.0, len(y))
    got = _model(cls, standardize_target=True, **kw).fit(X, y, sample_weight=weight)
    mean = np.average(y, weights=weight)
    scale = np.sqrt(np.average((y - mean) ** 2, weights=weight))
    by_hand = _model(cls, **kw).fit(X, (y - mean) / scale, sample_weight=weight)
    assert got.n_iter_ == by_hand.n_iter_
    np.testing.assert_allclose(got.predict(X), mean + scale * by_hand.predict(X), rtol=1e-9)


@pytest.mark.parametrize("cls", REGRESSORS)
def test_large_targets_beat_the_constant(cls):
    X, y = _data()
    Xv, yv = _data(seed=1)
    y, yv = MEAN + SCALE * y, MEAN + SCALE * yv
    pred = _model(cls, standardize_target=True).fit(X, y).predict(Xv)
    assert np.sqrt(np.mean((pred - yv) ** 2)) < 0.5 * yv.std()


@pytest.mark.parametrize("cls", REGRESSORS)
def test_eval_metric_sees_the_original_unit(cls):
    X, y = _data()
    Xv, yv = _data(seed=1)
    seen = []

    def metric(t, p):
        seen.append((t, p))
        return float(np.mean(np.abs(t - p)))

    model = _model(cls, standardize_target=True)
    model.fit(X, MEAN + SCALE * y, eval_set=(Xv, MEAN + SCALE * yv), eval_metric=metric)
    np.testing.assert_allclose(seen[0][0], MEAN + SCALE * yv)
    best = min(seen, key=lambda s: np.mean(np.abs(s[0] - s[1])))
    np.testing.assert_allclose(best[1], model.predict(Xv), rtol=1e-9)


@pytest.mark.parametrize("cls", REGRESSORS)
def test_constant_target(cls):
    X, _ = _data()
    model = _model(cls, standardize_target=True).fit(X, np.full(len(X), 7.0))
    np.testing.assert_allclose(model.predict(X), 7.0, atol=0.05)


@pytest.mark.parametrize("cls", REGRESSORS)
def test_incremental_training_is_rejected(cls):
    X, y = _data()
    with pytest.raises(ValueError, match="standardize_target"):
        _model(cls, standardize_target=True).partial_fit(X, y)
    with pytest.raises(ValueError, match="standardize_target"):
        _model(cls, standardize_target=True, warm_start=True).fit(X, y)


@pytest.mark.parametrize("cls", REGRESSORS)
def test_min_delta_has_the_original_unit(cls):
    X, y = _data()
    val = _data(seed=1)
    val = (val[0], MEAN + SCALE * val[1])
    y = MEAN + SCALE * y
    kw = dict(standardize_target=True, max_iter=30, patience=2)
    free = _model(cls, **kw).fit(X, y, eval_set=val)
    # An epoch improves half the mean squared error by far less than SCALE**2, but by
    # more than 1, which would end a fit that compares standardized losses.
    assert _model(cls, min_delta=1.0, **kw).fit(X, y, eval_set=val).n_iter_ > 3
    assert _model(cls, min_delta=SCALE**2, **kw).fit(X, y, eval_set=val).n_iter_ == 3
    assert free.n_iter_ >= 3
