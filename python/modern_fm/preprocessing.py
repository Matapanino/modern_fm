"""Preprocessing helpers (docs/data_format.md).

``CategoricalEncoder`` one-hot encodes integer-coded categorical columns into a
scipy CSR matrix and records, for every output column, the index of the raw
column it came from. That per-column field mapping is exactly what FFM needs::

    enc = CategoricalEncoder().fit(X_train_int)
    Xtr = enc.transform(X_train_int)
    FFMClassifier(...).fit(Xtr, y, field_ids=enc.field_ids_)

Each raw column becomes one field, so ``n_fields_ == n_features_in_``.

Columns named in ``numeric_features`` are numbers. An FM fed a raw number can only learn
a straight line from it; these columns are spread over quantile knots instead, which
gives a piecewise linear curve.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin

from ._base import check_is_fitted


def _check_2d(X):
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got ndim={X.ndim}")
    return X


def _is_missing(value):
    try:
        return value is None or bool(value != value)
    except TypeError:  # pandas.NA is neither true nor false
        return True


def _missing(x):
    """None, NaN, NaT and pandas.NA, which cannot be sorted or compared."""
    if x.dtype != object:
        return x != x
    return np.array([_is_missing(value) for value in x], dtype=bool)


def _numbers(x):
    """A numeric column as float64, with NaN for missing values."""
    return np.where(_missing(x), np.nan, x).astype(np.float64)


def _categories(x):
    """Sorted distinct values of one column. Missing values are one category, the last."""
    missing = _missing(x)
    cats = np.unique(x[~missing])
    if not missing.any():
        return cats
    return np.append(cats, np.nan if x.dtype == object else x[missing][:1])


def _lookup(x, cats):
    """(position in `cats`, whether it is there) of every value of one column."""
    missing, named = _missing(x), cats[~_missing(cats)]
    idx = np.full(len(x), len(named))
    idx[~missing] = np.searchsorted(named, x[~missing])
    # searchsorted gives an insertion point; the value is a known
    # category only when it lands exactly on an existing entry.
    known = idx < len(named)
    known[known] = named[idx[known]] == x[known]
    known[missing] = len(named) < len(cats)
    return idx, known


def _knots(x, n_knots):
    """`n_knots` distinct quantiles of the finite values of one column (or all of its
    values, if no more). Where a frequent value takes several quantiles, the other
    values fill up the rest."""
    x = _numbers(x)
    x = x[np.isfinite(x)]
    values = np.unique(x)
    if len(values) <= n_knots:
        return values
    knots = np.unique(np.quantile(x, np.linspace(0, 1, n_knots)))
    free = n_knots - len(knots)
    if free > 0:
        others = np.setdiff1d(values, knots)
        at = (np.arange(free) + 0.5) / free
        knots = np.union1d(knots, np.quantile(others, at, method="nearest"))
    return knots


def _interpolate(x, knots):
    """(rows, columns, weights) of one numeric column: column 0 marks a missing value,
    column 1 + i is knot i."""
    x = _numbers(x)
    missing = np.isnan(x)
    gaps, known = np.nonzero(missing)[0], np.nonzero(~missing)[0]
    if len(knots) == 0:  # no value was known in `fit`
        known = known[:0]
    if len(knots) < 2:
        left, right = np.zeros(len(known), dtype=np.int64), np.zeros(len(known))
    else:
        value = np.clip(x[known], knots[0], knots[-1])
        left = np.clip(np.searchsorted(knots, value, side="right") - 1, 0, len(knots) - 2)
        right = (value - knots[left]) / (knots[left + 1] - knots[left])
    rows = np.concatenate([gaps, known, known])
    cols = np.concatenate([np.zeros(len(gaps), dtype=np.int64), 1 + left, 2 + left])
    weights = np.concatenate([np.ones(len(gaps)), 1.0 - right, right])
    used = weights > 0
    return rows[used], cols[used], weights[used]


class CategoricalEncoder(TransformerMixin, BaseEstimator):
    """One-hot encode categorical columns to CSR, tracking field ids.

    Parameters
    ----------
    handle_unknown : {"ignore", "error"}, default "ignore"
        At ``transform`` time, categories not seen during ``fit`` either
        contribute no active column for that field ("ignore") or raise
        ("error").
    numeric_features : list of int, default None
        Indices of the columns that hold numbers. Each becomes one column that marks a
        missing value (NaN) and one column per knot. A value between two knots
        activates both, with weights that interpolate linearly; a value beyond the
        outer knots counts as the nearest one.
    n_knots : int, default 16
        Number of knots per numeric column, at evenly spaced quantiles of the training
        values. A column with fewer distinct values gets one knot for each.

    Learned attributes
    ------------------
    categories_ : list, the sorted categories of each input column (None if numeric). In
        an object column, missing values (None, NaN or pandas.NA) are one
        category, the last.
    knots_ : list, the sorted knots of each input column (None if categorical).
    field_ids_ : (n_features_out_,) int64, source column of each output column.
    n_features_in_, n_features_out_, n_fields_ : ints.
    """

    # For encoders pickled before these existed.
    numeric_features, n_knots = None, 16

    def __init__(self, handle_unknown="ignore", numeric_features=None, n_knots=16):
        self.handle_unknown = handle_unknown
        self.numeric_features = numeric_features
        self.n_knots = n_knots

    def fit(self, X):
        if self.handle_unknown not in ("ignore", "error"):
            raise ValueError(
                f"handle_unknown must be 'ignore' or 'error', got {self.handle_unknown!r}"
            )
        X = _check_2d(X)
        n_cols = X.shape[1]
        numeric = self._check_numeric(n_cols)
        self.categories_ = [None if c in numeric else _categories(X[:, c]) for c in range(n_cols)]
        self.knots_ = [_knots(X[:, c], self.n_knots) if c in numeric else None
                       for c in range(n_cols)]
        sizes = np.array(
            [len(cats) if knots is None else 1 + len(knots)
             for cats, knots in zip(self.categories_, self.knots_)],
            dtype=np.int64,
        )
        self.offsets_ = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self.n_features_in_ = n_cols
        self.n_features_out_ = int(self.offsets_[-1])
        self.n_fields_ = n_cols
        self.field_ids_ = np.repeat(np.arange(n_cols, dtype=np.int64), sizes)
        return self

    def _check_numeric(self, n_cols):
        columns = [] if self.numeric_features is None else list(self.numeric_features)
        valid = all(
            isinstance(c, (int, np.integer)) and not isinstance(c, bool) and 0 <= c < n_cols
            for c in columns
        )
        if not valid or len(set(columns)) < len(columns):
            raise ValueError(
                f"numeric_features must be distinct column indices below {n_cols}, "
                f"got {self.numeric_features!r}"
            )
        if columns and not (isinstance(self.n_knots, (int, np.integer)) and self.n_knots >= 2):
            raise ValueError(f"n_knots must be an integer >= 2, got {self.n_knots!r}")
        return set(columns)

    def transform(self, X):
        check_is_fitted(self, "categories_")
        X = _check_2d(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} columns, but the encoder was fitted with "
                f"{self.n_features_in_}"
            )
        n_rows = X.shape[0]
        knots = getattr(self, "knots_", None) or [None] * self.n_features_in_
        rows, cols, data = [], [], []
        for c in range(self.n_features_in_):
            if knots[c] is not None:
                r, col, weight = _interpolate(X[:, c], knots[c])
                rows.append(r)
                cols.append(self.offsets_[c] + col)
                data.append(weight)
                continue
            idx, known = _lookup(X[:, c], self.categories_[c])
            if self.handle_unknown == "error" and not known.all():
                raise ValueError(f"unknown category in column {c}")
            r = np.nonzero(known)[0]
            rows.append(r)
            cols.append(self.offsets_[c] + idx[r])
            data.append(np.ones(len(r)))
        rows = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
        cols = np.concatenate(cols) if cols else np.empty(0, dtype=np.int64)
        data = np.concatenate(data) if data else np.empty(0)
        return sp.csr_matrix((data, (rows, cols)), shape=(n_rows, self.n_features_out_))

    def fit_transform(self, X):
        return self.fit(X).transform(X)
