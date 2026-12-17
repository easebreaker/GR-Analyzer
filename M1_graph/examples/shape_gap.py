"""Paired exports of an equivalent reshape with an unexported intermediate."""

import argparse
from pathlib import Path
import onnx
from onnx import helper as h, TensorProto as T
from common.io import write


def generate(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for dim in ("L", 16, 32):
        x = h.make_tensor_value_info("X", T.FLOAT, [dim, 4])
        y = h.make_tensor_value_info("Y", T.FLOAT, [dim, 4])
        # Add computes [0, -1]. Reshape copies the first dimension and infers the width.
        initializers = [
            h.make_tensor("a", T.INT64, [2], [1, 0]),
            h.make_tensor("b", T.INT64, [2], [-1, -1]),
        ]
        nodes = [
            h.make_node("Add", ["a", "b"], ["target"], name="shape"),
            h.make_node("Reshape", ["X", "target"], ["flat"], name="reshape"),
            h.make_node("Relu", ["flat"], ["Y"], name="relu"),
        ]
        info = (
            [] if dim == "L" else [h.make_tensor_value_info("flat", T.FLOAT, [dim, 4])]
        )
        m = h.make_model(
            h.make_graph(
                nodes,
                "reshape_demo",
                [x],
                [y],
                initializer=initializers,
                value_info=info,
            ),
            opset_imports=[h.make_opsetid("", 17)],
        )
        onnx.checker.check_model(m, full_check=True)
        onnx.save(m, str(out / f"graph_{dim}.onnx"))
    write(
        out / "config.json",
        dict(
            synthetic=True,
            onnx=str(out / "graph_L.onnx"),
            static_onnx=str(out / "graph_{L}.onnx"),
            length_axis=dict(input="X", axis=0),
            context=dict(input_spec={"L": 16}),
            stages={},
            lengths=[16, 32],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    generate(parser.parse_args().out)
