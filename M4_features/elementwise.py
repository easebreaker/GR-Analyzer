import numpy as np
import math


def flops(shapes):
    if list(np.broadcast_shapes(*shapes[:-1])) != shapes[-1]:
        raise ValueError("elementwise shape mismatch")
    return math.prod(shapes[-1])
