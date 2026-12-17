from copy import deepcopy


def split(model, p):
    """Only called for a verified token-independent graph."""
    length = model.graph.input[0].type.tensor_type.shape.dim[0]
    if length.HasField("dim_value"):
        if length.dim_value % p:
            raise ValueError("length not divisible")
        model = deepcopy(model)
        del model.graph.value_info[:]
        for v in [*model.graph.input, *model.graph.output]:
            v.type.tensor_type.shape.dim[0].dim_value = length.dim_value // p
    return [model] * p
