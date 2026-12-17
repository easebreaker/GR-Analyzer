import numpy as np
import math


def flops(a, b, out):
    if not a or not b:
        raise ValueError("scalar MatMul")
    x = [1, *a] if len(a) == 1 else a
    y = [*b, 1] if len(b) == 1 else b
    expected = [
        *np.broadcast_shapes(x[:-2], y[:-2]),
        *a[-2:-1],
        *(b[-1:] if len(b) > 1 else []),
    ]
    if x[-1] != y[-2] or out != expected:
        raise ValueError("MatMul dimension mismatch")
    return 2 * math.prod(out) * x[-1]
