"""`n_jobs` only changes the speed (docs/optimization_spec.md, "Parallelism")."""

import multiprocessing
import sys

import numpy as np
import pytest
import scipy.sparse as sp
from modern_fm import FFMClassifier, FMClassifier, FMRegressor, FwFMClassifier, _backend

pytestmark = pytest.mark.skipif(_backend._rust is None, reason="the Rust backend is not built")

N_FIELDS, LEVELS = 9, 40


def _one_hot(n=3000, n_classes=2, seed=0):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, LEVELS, size=(n, N_FIELDS)) + np.arange(N_FIELDS) * LEVELS
    indptr = np.arange(0, n * N_FIELDS + 1, N_FIELDS)
    X = sp.csr_matrix(
        (rng.uniform(0.5, 1.5, codes.size), codes.ravel(), indptr), shape=(n, N_FIELDS * LEVELS)
    )
    return X, rng.integers(0, n_classes, size=n), np.repeat(np.arange(N_FIELDS), LEVELS)


def _fit(cls, X, y, field_ids, **kw):
    m = cls(n_factors=20, max_iter=2, random_state=0, dtype="float64", **kw)
    return m.fit(X, y) if cls in (FMClassifier, FMRegressor) else m.fit(X, y, field_ids=field_ids)


@pytest.mark.parametrize("optimizer", ["adagrad", "adam", "ftrl"])
@pytest.mark.parametrize("batch_size", [1, 700, 3000])
@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("cls", [FMClassifier, FFMClassifier, FwFMClassifier])
def test_n_jobs_does_not_change_the_result(cls, n_classes, batch_size, optimizer):
    X, y, field_ids = _one_hot(n_classes=n_classes)
    kw = dict(batch_size=batch_size, optimizer=optimizer)
    one = _fit(cls, X, y, field_ids, n_jobs=1, **kw)
    for n_jobs in (2, 7):
        many = _fit(cls, X, y, field_ids, n_jobs=n_jobs, **kw)
        np.testing.assert_array_equal(many.w0_, one.w0_)
        np.testing.assert_array_equal(many.w_, one.w_)
        np.testing.assert_array_equal(many.V_, one.V_)
        for X_new in (X, X.toarray()):
            np.testing.assert_array_equal(many.predict_proba(X_new), one.predict_proba(X_new))


def test_a_feature_in_every_row_and_empty_columns():
    X, y, _ = _one_hot()
    X = sp.hstack([sp.csr_matrix((X.shape[0], 50)), np.ones((X.shape[0], 1)), X]).tocsr()
    one = _fit(FMRegressor, X, y, None, batch_size=1500, n_jobs=1)
    many = _fit(FMRegressor, X, y, None, batch_size=1500, n_jobs=8)
    np.testing.assert_array_equal(many.w_, one.w_)
    np.testing.assert_array_equal(many.V_, one.V_)


@pytest.mark.parametrize("cls", [FMClassifier, FFMClassifier, FwFMClassifier])
def test_per_row_training_of_unsorted_and_repeated_columns(cls):
    """The in-place path needs distinct columns in a row; others take the batch path."""
    X, y, field_ids = _one_hot(n=300)
    order = np.random.default_rng(1).permuted(np.tile(np.arange(N_FIELDS), (300, 1)), axis=1)
    take = (order + np.arange(300)[:, None] * N_FIELDS).ravel()
    unsorted = sp.csr_matrix((X.data[take], X.indices[take], X.indptr), shape=X.shape)
    a, b = (_fit(cls, M, y, field_ids, batch_size=1) for M in (X, unsorted))
    np.testing.assert_allclose(b.w_, a.w_, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(b.V_, a.V_, rtol=1e-9, atol=1e-12)

    # Averaging over a batch of one row by hand: the batch path with one-row batches
    # is what batch_size=1 means, also when a column repeats.
    repeated = X.copy()
    repeated.indices[1::N_FIELDS] = repeated.indices[0::N_FIELDS]
    m = _fit(cls, repeated, y, field_ids, batch_size=1)
    assert np.isfinite(m.V_).all()


def _child(model, X, queue):
    queue.put(model.predict_proba(X)[:, 1])


@pytest.mark.skipif(
    sys.platform == "win32" or "fork" not in multiprocessing.get_all_start_methods(),
    reason="needs fork",
)
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_child_does_not_wait_for_the_parents_threads():
    X, y, _ = _one_hot()
    X = sp.vstack([X] * 20).tocsr()
    m = _fit(FMClassifier, X, np.tile(y, 20), None, batch_size=4096, n_jobs=4)
    want = m.predict_proba(X)[:, 1]
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    child = ctx.Process(target=_child, args=(m, X, queue))
    child.start()
    try:
        np.testing.assert_array_equal(queue.get(timeout=30), want)
    finally:
        child.join(timeout=5)
        if child.is_alive():
            child.kill()
