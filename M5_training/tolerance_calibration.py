import numpy as np


def calibrate_tolerance(rows, q=0.95):
    residuals = [max(0.0, r["label_us"] - r["prediction_us"]) for r in rows]
    return (
        float(np.quantile(residuals, q)) if len({r["L"] for r in rows}) >= 2 else None
    )
