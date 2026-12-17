import math
from M5_training.dataset import environment
from M5_training.empirical import predict
from .category_fallback import shared
from .op_upperlimit import upperlimit


def dispatch(row, f, c, store):
    models = [
        m
        for m in store.get("models", [])
        if m["context"] == environment(c)
        and row["granularity"] == m["granularity"]
        and all(
            isinstance(f.get(k), (int, float)) and math.isfinite(f[k])
            for k in m["feature_order"]
        )
    ]
    for sig in (row["signature"], None):
        for m in models:
            if m["signature"] == sig and m["category"] == row["category"]:
                if sig is None:
                    return m, shared(m, f, store, c), "L2", "category"
                return m, predict(m, f), "L1", "exact"
    ref = upperlimit(models, f, c)
    if ref:
        return *ref, "L3", "op_upperlimit"
    return None, c.get("default_us", 100.0), "L3", "default"
