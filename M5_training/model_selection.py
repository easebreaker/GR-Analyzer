from sklearn.model_selection import GroupKFold
from .empirical import estimate, fit
import numpy as np


def select(x, y, groups):
    n = min(3, len(set(groups)))
    scores = {}
    if n < 2:
        return "linear", scores
    folds = list(GroupKFold(n).split(x, y, groups))
    for name in ("linear", "polynomial", "forest"):
        errors = []
        for train, val in folds:
            w = fit(name, x[train], y[train])
            errors.extend(abs(estimate(w, x[i]) - y[i]) for i in val)
        scores[name] = float(np.mean(errors))
    return min(scores, key=lambda k: round(scores[k], 10)), scores
