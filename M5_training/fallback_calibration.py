import numpy as np


def calibrate_fallback(rows, q=0.9):
    ratios = [r["label_us"] / max(1e-6, r["prediction_us"]) for r in rows]
    return (
        max(1.0, float(np.quantile(ratios, q)))
        if len({r["L"] for r in rows}) >= 2
        else None
    )
