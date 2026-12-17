import tempfile
from pathlib import Path
import onnx
from common.schemas import VERSION
from .templates import cp, tp


def pattern(g, fixed_length=None):
    error = ValueError("unsupported_template")
    if (
        len(g.input) != 1
        or len(g.output) != 1
        or len(g.initializer) != 3
        or [n.op_type for n in g.node] != ["MatMul", "Add", "Sigmoid", "Mul", "MatMul"]
        or any(n.domain or n.attribute or len(n.output) != 1 for n in g.node)
    ):
        raise error
    a, b, c, d, e = g.node
    X, Y = g.input[0], g.output[0]
    if (
        a.input[0] != X.name
        or b.input[0] != a.output[0]
        or list(c.input) != [b.output[0]]
        or sorted(d.input) != sorted([b.output[0], c.output[0]])
        or e.input[0] != d.output[0]
        or e.output[0] != Y.name
    ):
        raise error
    names = [n.input[1] for n in (a, b, e)]
    tensors = {w.name: w for w in g.initializer}
    if set(names) != set(tensors) or any(
        w.data_type != onnx.TensorProto.FLOAT16 for w in tensors.values()
    ):
        raise error
    w, bias, w2 = [tensors[n].dims for n in names]
    if (
        len(w) != 2
        or len(w2) != 2
        or list(bias) != [w[1]]
        or w2[0] != w[1]
        or min(*w, *w2) <= 0
    ):
        raise error
    for io, width in [(X, w[0]), (Y, w2[1])]:
        t = io.type.tensor_type
        dims = t.shape.dim
        if (
            t.elem_type != onnx.TensorProto.FLOAT16
            or len(dims) != 2
            or (
                dims[0].dim_value != fixed_length
                if fixed_length is not None
                else dims[0].dim_param != "L"
            )
            or dims[1].dim_value != width
        ):
            raise error
    return names, w2[1] * 2


def transform(graph, stage_id, strategy, p):
    path = graph["graph_path"]
    device = graph.get("device_id", graph.get("context", {}).get("device_id"))
    cid = f"{device}-{strategy}-{p}"
    result = dict(
        schema_version=VERSION,
        run_id=graph.get("run_id", "transform"),
        candidate_id=cid,
        device_id=device,
        p=p,
        strategy=strategy,
        rank_graph_paths=[],
        layout={},
        communication=dict(type="none", bytes=0, bytes_per_token=0),
        structural_status="unsupported_template",
        deployability_status="analysis_only",
    )
    if stage_id not in (None, "all") or type(p) != int:
        return result
    if p == 1 and strategy == "serial":
        onnx.checker.check_model(str(path))
        return dict(
            result,
            structural_status="valid",
            rank_graph_paths=[str(path)],
            layout=dict(input="full", output="full"),
        )
    if strategy not in ("tp", "cp") or p not in (2, 4, 8):
        return result
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    try:
        names, size = pattern(
            model.graph,
            graph["input_spec"]["L"] if graph.get("graph_mode") == "static" else None,
        )
        if strategy == "tp":
            locals_ = list(tp.split(model, names, p))
            result.update(
                layout=dict(
                    input="replicated", output="partial_sum", weight_axes=[1, 0, 0]
                ),
                communication=dict(
                    type="AllReduce",
                    op="sum",
                    bytes_per_token=size,
                    bytes=(
                        size * graph["input_spec"]["L"]
                        if type(graph.get("input_spec", {}).get("L")) == int
                        else None
                    ),
                ),
            )
        else:
            locals_ = cp.split(model, p)
            result.update(
                layout=dict(input="token_sharded", output="token_sharded", axis=0)
            )
    except ValueError as exc:
        return dict(result, reason=str(exc))
    out = (
        Path(graph.get("out") or tempfile.mkdtemp(prefix="ranks-")) / f"{strategy}_{p}"
    )
    out.mkdir(exist_ok=True, parents=True)
    for rank, local in enumerate(locals_):
        target = out / f"rank_{rank}.onnx"
        if target.resolve() == Path(path).resolve():
            raise ValueError("output would overwrite source")
        onnx.checker.check_model(local, full_check=True)
        onnx.save(local, str(target))
        result["rank_graph_paths"].append(str(target))
    return dict(result, structural_status="valid")
