from copy import deepcopy
import numpy as np
from onnx import numpy_helper


def split(model, names, p):
    weights = {w.name: numpy_helper.to_array(w) for w in model.graph.initializer}
    if weights[names[0]].shape[1] % p:
        raise ValueError("hidden dimension not divisible")
    for rank in range(p):
        local = deepcopy(model)
        del local.graph.value_info[:]
        for tensor in local.graph.initializer:
            axis = (1, 0, 0)[names.index(tensor.name)]
            part = np.split(weights[tensor.name], p, axis=axis)[rank]
            tensor.CopyFrom(numpy_helper.from_array(part, tensor.name))
        yield local
