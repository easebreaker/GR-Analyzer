import onnx


def infer(model, spec):
    onnx.checker.check_model(model)
    for v in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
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


def bindings(model, spec, mode, axis):
    """Check the physical length axis before specializing symbolic dimensions."""
    if "L" not in spec:
        return spec
    length = spec["L"]
    if type(length) is not int or length <= 0:
        raise ValueError("invalid L")
    initializers = {w.name for w in model.graph.initializer}
    inputs = {
        v.name: v.type.tensor_type.shape.dim
        for v in model.graph.input
        if v.name not in initializers
    }
    if axis is None:
        if any(d.dim_param == "L" for dims in inputs.values() for d in dims):
            if mode == "static":
                raise ValueError("expected a fixed length axis, found symbolic L")
            return spec
        if len(inputs) != 1:
            raise ValueError("specify length_axis: {input: name, axis: index}")
        if mode == "dynamic":
            raise ValueError("No L symbol, configure length_axis explicitly")
        axis = {"input": next(iter(inputs)), "axis": 0}
    name, index = axis["input"], axis["axis"]
    if (
        name not in inputs
        or type(index) is not int
        or not 0 <= index < len(inputs[name])
    ):
        raise ValueError(f"invalid length_axis {axis}")
    dim = inputs[name][index]
    if dim.HasField("dim_value"):
        if mode == "dynamic" or dim.dim_value != length:
            raise ValueError(
                f"{name}[{index}] fixed at {dim.dim_value}, requested {mode} L={length}"
            )
        return spec
    if mode == "static" or not dim.dim_param:
        raise ValueError(
            f"{name}[{index}] must have a fixed length for static or a named symbol for dynamic"
        )
    if dim.dim_param in spec and spec[dim.dim_param] != length:
        raise ValueError("conflicting length symbol")
    return {**spec, dim.dim_param: length}


def intermediate_shapes(model):
    g = model.graph
    outputs = {o.name for o in g.output}
    names = {s for n in g.node for s in n.output if s and s not in outputs}
    complete = set()
    for v in g.value_info:
        t = v.type.tensor_type
        if (
            v.name in names
            and t.HasField("shape")
            and all(d.HasField("dim_value") for d in t.shape.dim)
        ):
            complete.add(v.name)
    return names, complete
