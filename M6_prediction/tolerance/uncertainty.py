import math


def check(v):
    if not math.isfinite(v) or v < 0:
        raise ValueError("expected finite nonnegative time or ratio")
    return v
