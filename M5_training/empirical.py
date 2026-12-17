"""Export numerical coefficients and tree arrays only."""

import math
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor


def fit(kind, x, y):
    if kind == "forest":
        estimator = RandomForestRegressor(n_estimators=12, random_state=42).fit(x, y)
        return dict(
            trees=[
                {
                    k: getattr(e.tree_, k).flatten().tolist()
                    for k in (
                        "children_left",
                        "children_right",
                        "feature",
                        "threshold",
                        "value",
                    )
                }
                for e in estimator.estimators_
            ]
        )
    scale = np.maximum(np.abs(x).max(axis=0), 1)
    poly = PolynomialFeatures(1 if kind == "linear" else 2, include_bias=False)
    lr = LinearRegression().fit(poly.fit_transform(x / scale), y)
    return dict(
        scale=scale.tolist(),
        powers=poly.powers_.tolist(),
        coef=lr.coef_.tolist(),
        bias=float(lr.intercept_),
    )


def tree(t, x):
    i = 0
    for _ in range(len(t["value"])):
        if t["children_left"][i] == -1:
            return t["value"][i]
        i = t[
            (
                "children_left"
                if np.float32(x[t["feature"][i]]) <= t["threshold"][i]
                else "children_right"
            )
        ][i]
    raise ValueError("cyclic tree")


def estimate(w, x):
    if "trees" in w:
        value = sum(tree(t, x) for t in w["trees"]) / len(w["trees"])
    else:
        z = [a / b for a, b in zip(x, w["scale"])]
        value = w["bias"] + sum(
            c * math.prod(v**p for v, p in zip(z, powers))
            for c, powers in zip(w["coef"], w["powers"])
        )
    if not math.isfinite(value):
        raise ValueError("invalid estimate")
    return max(float(value), 1e-9)


def predict(m, f):
    return estimate(m["weights"], [f[k] for k in m["feature_order"]])
