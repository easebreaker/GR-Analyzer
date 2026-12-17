import onnx


def infer(model, spec):
    onnx.checker.check_model(model)
    for v in model.graph.input:
        for d in v.type.tensor_type.shape.dim:
            if d.dim_param and d.dim_param in spec:
                size = spec[d.dim_param]
                if type(size) != int or size <= 0:
                    raise ValueError("invalid dimension")
                d.dim_value = size
    g = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    tensors = {}
    for v in [*g.input, *g.output, *g.value_info]:
        t = v.type.tensor_type
        shape = (
            [
                d.dim_value if d.HasField("dim_value") else d.dim_param or None
                for d in t.shape.dim
            ]
            if t.HasField("shape")
            else None
        )
        tensors[v.name] = dict(shape=shape, dtype=typename(t.elem_type))
    for w in g.initializer:
        tensors[w.name] = dict(
            shape=list(w.dims), dtype=typename(w.data_type), initializer=True
        )
    return g, tensors


def typename(code):
    return {1: "float32", 11: "float64", 0: None}.get(
        code, onnx.TensorProto.DataType.Name(code).lower()
    )
