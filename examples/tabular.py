"""A table with numeric and categorical columns: encoding, averaging, target scale.

Run from the repo root:

    .venv/bin/python examples/tabular.py
"""

import numpy as np
from modern_fm import CategoricalEncoder, FwFMRegressor

rng = np.random.default_rng(0)
n = 6000
area = rng.lognormal(4.5, 0.4, size=n)
year = rng.integers(1950, 2025, size=n).astype(float)
city = rng.choice(["Kyoto", "Nara", "Osaka", "Tokyo"], size=n)
per_m2 = np.select([city == "Tokyo", city == "Osaka"], [11_000, 7_000], 4_000)
price = per_m2 * area * (1 - 0.3 * np.sin((year - 1950) / 20)) + rng.normal(0, 50_000, n)
year[rng.random(n) < 0.05] = np.nan  # a missing value gets a column of its own

X = np.column_stack([area, year, city]).astype(object)
train, valid, test = np.split(rng.permutation(n), [4000, 5000])


# Numeric columns become weights on the two nearest quantile knots, so the model learns
# a curve per column, and products of two curves. Each raw column is one field.
encoder = CategoricalEncoder(numeric_features=[0, 1]).fit(X[train])
Z = encoder.transform(X)

# The optimizer's steps do not grow with the target, so prices need a smaller unit.
mean, scale = price[train].mean(), price[train].std()
y = (price - mean) / scale

model = FwFMRegressor(
    average=True,  # keep the mean of the per-epoch parameters
    l2_factors=1e-3,
    max_iter=100,
    random_state=0,
)
model.fit(Z[train], y[train], field_ids=encoder.field_ids_, eval_set=(Z[valid], y[valid]))

error = mean + scale * model.predict(Z[test]) - price[test]
print(f"predict the mean : RMSE {np.std(price[test]):10,.0f}")
print(f"FwFMRegressor    : RMSE {np.sqrt(np.mean(error**2)):10,.0f}  ({model.n_iter_} epochs)")
