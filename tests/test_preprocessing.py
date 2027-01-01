"""Tests for CategoricalEncoder (docs/data_format.md)."""

import numpy as np
import pytest
import scipy.sparse as sp
from modern_fm import CategoricalEncoder, FFMClassifier, NotFittedError


def test_basic_one_hot_and_field_ids():
    X = np.array([[0, 10], [1, 10], [0, 20]])
    enc = CategoricalEncoder()
    Xt = enc.fit_transform(X)
    assert sp.issparse(Xt)
    # column 0 categories {0,1} -> 2 cols; column 1 categories {10,20} -> 2 cols
    assert enc.n_features_out_ == 4
    assert enc.n_fields_ == 2
    np.testing.assert_array_equal(enc.field_ids_, [0, 0, 1, 1])
    expected = np.array(
        [
            [1, 0, 1, 0],  # cat0=0 -> col0 ; cat1=10 -> col2
            [0, 1, 1, 0],  # cat0=1 -> col1 ; cat1=10 -> col2
            [1, 0, 0, 1],  # cat0=0 -> col0 ; cat1=20 -> col3
        ]
    )
    np.testing.assert_array_equal(Xt.toarray(), expected)
    # exactly one active column per original column, per row
    np.testing.assert_array_equal(np.asarray(Xt.sum(axis=1)).ravel(), [2, 2, 2])


def test_non_contiguous_integer_categories():
    # categories need not be 0..K-1; encoder maps via sorted unique
    enc = CategoricalEncoder().fit(np.array([[5], [9], [5]]))
    np.testing.assert_array_equal(enc.categories_[0], [5, 9])
    np.testing.assert_array_equal(enc.transform(np.array([[9], [5]])).toarray(), [[0, 1], [1, 0]])


def test_unknown_category_ignored():
    enc = CategoricalEncoder().fit(np.array([[0], [1]]))
    Xt = enc.transform(np.array([[0], [5]]))  # 5 is unseen -> no active column
    np.testing.assert_array_equal(Xt.toarray(), [[1, 0], [0, 0]])


def test_unknown_category_error():
    enc = CategoricalEncoder(handle_unknown="error").fit(np.array([[0], [1]]))
    with pytest.raises(ValueError, match="unknown category"):
        enc.transform(np.array([[2]]))


def test_invalid_handle_unknown_raises_at_fit():
    with pytest.raises(ValueError, match="handle_unknown"):
        CategoricalEncoder(handle_unknown="boom").fit(np.array([[0]]))


def test_transform_before_fit_raises():
    with pytest.raises(NotFittedError):
        CategoricalEncoder().transform(np.array([[0]]))


def test_feature_count_mismatch_raises():
    enc = CategoricalEncoder().fit(np.array([[0, 1], [1, 0]]))
    with pytest.raises(ValueError, match="columns"):
        enc.transform(np.array([[0]]))


def test_params_roundtrip():
    enc = CategoricalEncoder(handle_unknown="error")
    assert enc.get_params() == {
        "handle_unknown": "error", "numeric_features": None, "n_knots": 16
    }
    clone = CategoricalEncoder().set_params(handle_unknown="error")
    assert clone.handle_unknown == "error"


def test_output_feeds_ffm_classifier():
    rng = np.random.default_rng(0)
    Xint = rng.integers(0, 4, size=(60, 3))
    y = (Xint[:, 0] + Xint[:, 1] >= 4).astype(int)
    enc = CategoricalEncoder()
    Xt = enc.fit_transform(Xint)
    model = FFMClassifier(n_factors=4, max_iter=30, random_state=0)
    model.fit(Xt, y, field_ids=enc.field_ids_)
    proba = model.predict_proba(Xt)
    assert proba.shape == (60, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)


# --- numeric_features: linear interpolation between quantile knots -----------------


def _numeric(values, **kw):
    X = np.asarray(values, dtype=float)[:, None]
    return X, CategoricalEncoder(numeric_features=[0], **kw).fit(X)


def test_numeric_columns_interpolate_between_quantile_knots():
    X, enc = _numeric([0.0, 1.0, 2.0, 4.0, 10.0], n_knots=3)  # quantiles 0, 1/2, 1
    np.testing.assert_array_equal(enc.knots_[0], [0.0, 2.0, 10.0])
    assert enc.categories_[0] is None
    got = enc.transform([[0.0], [1.0], [2.0], [4.0], [10.0]]).toarray()
    # columns: missing, then one per knot
    expected = [[0, 1, 0, 0], [0, 0.5, 0.5, 0], [0, 0, 1, 0], [0, 0, 0.75, 0.25], [0, 0, 0, 1]]
    np.testing.assert_allclose(got, expected)


def test_numeric_columns_reproduce_the_value():
    """The knots times their weights give back every value between the outer knots."""
    x = np.random.default_rng(0).lognormal(size=500)
    X, enc = _numeric(x)
    assert len(enc.knots_[0]) == 16
    Z = enc.transform(X)
    np.testing.assert_allclose(Z[:, 1:] @ enc.knots_[0], x)
    np.testing.assert_allclose(np.asarray(Z.sum(axis=1)).ravel(), 1.0)
    assert np.diff(Z.indptr).max() == 2 and (Z.data > 0).all()


def test_numeric_missing_and_out_of_range():
    _, enc = _numeric([1.0, 2.0, np.nan, 3.0], n_knots=3)
    got = enc.transform([[np.nan], [-5.0], [99.0], [np.inf], [-np.inf]]).toarray()
    np.testing.assert_array_equal(
        got, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1], [0, 1, 0, 0]]
    )


def test_numeric_degenerate_columns():
    X, enc = _numeric([3.0, 3.0, 3.0])
    np.testing.assert_array_equal(enc.transform(X).toarray(), [[0, 1]] * 3)
    X, enc = _numeric([np.nan, np.nan])
    np.testing.assert_array_equal(enc.transform([[np.nan], [2.0]]).toarray(), [[1], [0]])


def test_numeric_and_categorical_columns_in_one_matrix():
    X = np.array([["a", 0.0], ["b", 1.0], ["a", None], ["c", 3.0]], dtype=object)
    enc = CategoricalEncoder(numeric_features=[1], n_knots=2).fit(X)
    np.testing.assert_array_equal(enc.field_ids_, [0, 0, 0, 1, 1, 1])
    assert enc.n_fields_ == 2 and enc.n_features_out_ == 6
    Z = enc.transform(X)
    assert Z.has_sorted_indices
    np.testing.assert_allclose(
        Z.toarray(),
        [[1, 0, 0, 0, 1, 0], [0, 1, 0, 0, 2 / 3, 1 / 3], [1, 0, 0, 1, 0, 0], [0, 0, 1, 0, 0, 1]],
    )


def test_numeric_columns_are_never_unknown():
    _, enc = _numeric([1.0, 2.0], handle_unknown="error")
    enc.transform([[7.0], [np.nan]])


@pytest.mark.parametrize("columns", [[2], [-1], [0, 0], [0.5], "a"])
def test_invalid_numeric_features(columns):
    with pytest.raises(ValueError, match="numeric_features"):
        CategoricalEncoder(numeric_features=columns).fit(np.zeros((3, 2)))


@pytest.mark.parametrize("n_knots", [1, 0, 2.5])
def test_invalid_n_knots(n_knots):
    with pytest.raises(ValueError, match="n_knots"):
        CategoricalEncoder(numeric_features=[0], n_knots=n_knots).fit(np.zeros((3, 2)))


def test_fm_learns_a_curve_from_the_knots():
    from modern_fm import FMRegressor

    x = np.random.default_rng(0).uniform(-3, 3, size=(600, 1))
    y = np.sin(2 * x[:, 0])
    Z = CategoricalEncoder(numeric_features=[0]).fit_transform(x)
    kw = dict(random_state=0, max_iter=40)
    curve = FMRegressor(**kw).fit(Z, y).predict(Z)
    line = FMRegressor(**kw).fit(x, y).predict(x)
    assert np.mean((curve - y) ** 2) < 0.1 * np.mean((line - y) ** 2)


@pytest.mark.parametrize("gap", [None, np.nan])
def test_missing_strings_are_a_category(gap):
    X = np.array([["b"], [gap], ["a"], ["b"]], dtype=object)
    enc = CategoricalEncoder(handle_unknown="error").fit(X)
    assert list(enc.categories_[0][:2]) == ["a", "b"] and enc.n_features_out_ == 3
    np.testing.assert_array_equal(
        enc.transform(X).toarray(), [[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]]
    )


def test_missing_strings_unseen_in_fit_are_unknown():
    X = np.array([["b"], ["a"]], dtype=object)
    gap = np.array([[None], ["a"]], dtype=object)
    np.testing.assert_array_equal(CategoricalEncoder().fit(X).transform(gap).toarray(),
                                  [[0, 0], [1, 0]])
    with pytest.raises(ValueError, match="unknown category"):
        CategoricalEncoder(handle_unknown="error").fit(X).transform(gap)


def test_tied_quantiles_are_replaced_by_other_values():
    """A column that is mostly zero keeps its full number of knots."""
    x = np.r_[np.zeros(900), np.arange(1.0, 101.0)]
    _, enc = _numeric(x, n_knots=8)
    knots = enc.knots_[0]
    assert len(knots) == 8 and knots[0] == 0.0 and knots[-1] == 100.0
    assert np.diff(knots).max() < 30
    _, enc = _numeric([0.0] * 50 + [1.0, 2.0], n_knots=8)
    np.testing.assert_array_equal(enc.knots_[0], [0.0, 1.0, 2.0])


def test_pandas_missing_values():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({
        "number": pd.array([0.0, None, 2.0], dtype="Float64"),
        "text": pd.array(["a", None, "b"], dtype="string"),
    })
    Z = CategoricalEncoder(numeric_features=[0], n_knots=2).fit_transform(frame)
    np.testing.assert_allclose(
        Z.toarray(), [[0, 1, 0, 1, 0, 0], [1, 0, 0, 0, 0, 1], [0, 0, 1, 0, 1, 0]]
    )


def test_encoder_pickled_by_an_older_version():
    X = np.array([[0, 10], [1, 20]])
    enc = CategoricalEncoder().fit(X)
    for name in ("knots_", "numeric_features", "n_knots"):
        del enc.__dict__[name]  # as unpickled from 1.1
    assert enc.get_params()["numeric_features"] is None
    np.testing.assert_array_equal(enc.transform(X).toarray(), [[1, 0, 1, 0], [0, 1, 0, 1]])


def test_few_values_get_one_knot_each():
    _, enc = _numeric([0.0, 1.0], n_knots=16)
    np.testing.assert_array_equal(enc.knots_[0], [0.0, 1.0])
    _, enc = _numeric([0.0, 0.0, 1.0, 5.0], n_knots=4)
    np.testing.assert_array_equal(enc.knots_[0], [0.0, 1.0, 5.0])


@pytest.mark.parametrize(
    "x",
    [
        np.array([2.0, np.nan, 1.0, np.nan]),
        np.array(["2024-01-02", "NaT", "2024-01-01", "NaT"], dtype="datetime64[D]"),
    ],
)
def test_nan_in_a_typed_column_is_the_last_category(x):
    enc = CategoricalEncoder(handle_unknown="error")
    Z = enc.fit_transform(x[:, None])
    np.testing.assert_array_equal(Z.toarray(), [[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 0, 1]])
    assert len(enc.categories_[0]) == 3


def test_numeric_features_rejects_a_mask():
    with pytest.raises(ValueError, match="numeric_features"):
        CategoricalEncoder(numeric_features=[False, True]).fit(np.ones((3, 2)))
