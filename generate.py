"""Seed 42. Synthetic latency = fixture duration * L/16, plus fixed 2+1 us."""

import math
from common.demo import *
from common.io import write
from common.schemas import VERSION

ops = ["MatMul", "Add", "Sigmoid", "Mul", "MatMul"]
inputs = [["X", "W"], ["H", "Bias"], ["A"], ["A", "S"], ["M", "W2"]]
outputs = ["H", "A", "S", "M", "Y"]


def graph(L):
    ctx = context(L)
    dims = {
        "X": [L, 4],
        "W": [4, 8],
        "Bias": [8],
        "W2": [8, 4],
        "Y": [L, 4],
        **{s: [L, 8] for s in outputs[:-1]},
    }
    nodes = []
    for i, (op, ins, out) in enumerate(zip(ops, inputs, outputs)):
        name = f"n{i}"
        nodes.append(
            dict(
                node_id=name,
                op_type=op,
                domain="",
                attrs={},
                inputs=ins,
                outputs=[out],
                input_shapes=[dims[t] for t in ins],
                output_shapes=[dims[out]],
                dtypes=["float16"] * (len(ins) + 1),
                stage_id="A" if i < 2 else "B",
                source_ids=[name],
                dependencies=[f"n{outputs.index(t)}" for t in ins if t in outputs],
            )
        )
    return dict(
        schema_version=VERSION,
        run_id=ctx["run_id"],
        graph_id="toy",
        context=ctx,
        input_spec={"L": L},
        graph_path="data/fixtures/graph.onnx",
        nodes=nodes,
        tensors={k: dict(shape=v, dtype="float16") for k, v in dims.items()},
        unresolved_shapes=[],
    )


def profile(L):
    g = graph(L)
    events = []
    now = 0
    for j, (op, d) in enumerate(
        zip(
            ["MatMulV3", "Add", "Sigmoid", "Mul", "MatMulV3", "Cast"],
            [10, 2, 3, 2, 8, 1],
        )
    ):
        n = g["nodes"][min(j, 4)]
        duration = d * L / 16
        events.append(
            dict(
                event_id=f"L{L}-e{j}",
                kernel_type=op,
                shape=(
                    n["input_shapes"] + n["output_shapes"]
                    if j < 5
                    else [[L, 4], [L, 4]]
                ),
                dtype="float16",
                duration_us=duration,
                start_us=now,
                end_us=now + duration,
                rank=0,
                stream=0,
                core_type="synthetic",
                correlation_id=n["node_id"],
            )
        )
        now += duration
    return dict(
        schema_version=VERSION,
        run_id=g["run_id"],
        context=g["context"],
        kernel_events=events,
        op_events=[
            dict(node_id=f"n{i}", duration_us=d * L / 16)
            for i, d in enumerate([10, 2, 3, 2, 9])
        ],
        stage_events=[
            dict(stage_id=s, duration_us=d * L / 16) for s, d in zip("AB", [12, 14])
        ],
        gap_us=2,
        boundary_us=1,
        e2e_us=now + 3,
    )


def features(p):
    ctx = p["context"]
    L = ctx["input_spec"]["L"]
    rows = []

    def add(key, level, op, d, shapes):
        cat = "Stage"
        f = {"L": L}
        if shapes:
            cat = (
                "Matrix"
                if op.startswith("MatMul")
                else "Movement" if op == "Cast" else "Elementwise"
            )
            f = {
                "numel": math.prod(shapes[-1]),
                "logical_bytes": 2 * sum(map(math.prod, shapes)),
            }
            if cat != "Movement":
                f["flops"] = 64 * L if cat == "Matrix" else f["numel"]
        rows.append(
            dict(
                schema_version=VERSION,
                run_id=ctx["run_id"],
                object_id=key,
                granularity=level,
                signature=op,
                category=cat,
                features=f,
                feature_units={
                    k: "bytes" if k == "logical_bytes" else "count" for k in f
                },
                context=ctx,
                label_us=d,
                missing_features=[],
            )
        )

    for e in p["kernel_events"]:
        add(e["event_id"], "kernel", e["kernel_type"], e["duration_us"], e["shape"])
    for n, e in zip(graph(L)["nodes"], p["op_events"]):
        add(
            e["node_id"],
            "op",
            n["op_type"],
            e["duration_us"],
            n["input_shapes"] + n["output_shapes"],
        )
    for s in p["stage_events"]:
        add(s["stage_id"], "stage", s["stage_id"], s["duration_us"], None)
    return rows


if __name__ == "__main__":
    profiles = [profile(L) for L in sorted(sum(split.values(), []))]
    for p in profiles:
        write(FIX / "runs" / (p["run_id"] + ".json"), p)
    for name, obj in dict(
        graph=graph(16),
        profile=profile(16),
        profiles=profiles,
        features=sum(map(features, profiles), []),
        extrapolation=profile(320),
        masked=graph(16),
    ).items():
        if name == "masked":
            obj["nodes"][-1]["source_ids"] = []
        write(FIX / (name + ".json"), obj)
    write(FIX / "events.csv", profile(16)["kernel_events"])
    import onnx, numpy as np
    from onnx import helper as h

    rng = np.random.default_rng(42)
    tensors = [
        onnx.numpy_helper.from_array(rng.normal(size=shape).astype("float16"), name)
        for name, shape in zip(["W", "Bias", "W2"], [(4, 8), (8,), (8, 4)])
    ]
    nodes = [
        h.make_node(op, ins, [out], name=f"n{i}")
        for i, (op, ins, out) in enumerate(zip(ops, inputs, outputs))
    ]

    def io(name):
        return [h.make_tensor_value_info(name, onnx.TensorProto.FLOAT16, ["L", 4])]

    model = h.make_model(
        h.make_graph(nodes, "toy", io("X"), io("Y"), initializer=tensors),
        opset_imports=[h.make_opsetid("", 17)],
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(FIX / "graph.onnx"))
    # Unseen graph and operator. No measured labels or rules are generated for it.
    model.graph.name = "held_out"
    model.graph.node[2].op_type = "Tanh"
    onnx.checker.check_model(model)
    onnx.save(model, str(FIX / "held_out.onnx"))

    # Only the toy model has this known specialization contract.
    from copy import deepcopy
    from common.io import read

    source = onnx.load(str(FIX / "graph.onnx"))
    folder = FIX / "static"
    folder.mkdir(exist_ok=True)
    for length in sorted(
        set(read(FIX.parents[1] / "configs/demo.yaml")["lengths"] + [320])
    ):
        fixed = deepcopy(source)
        for v in [*fixed.graph.input, *fixed.graph.output]:
            v.type.tensor_type.shape.dim[0].dim_value = length
        fixed = onnx.shape_inference.infer_shapes(fixed, strict_mode=True)
        onnx.checker.check_model(fixed)
        onnx.save(fixed, str(folder / f"graph_{length}.onnx"))
