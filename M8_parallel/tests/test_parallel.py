import numpy as np
import onnx
from onnx.numpy_helper import to_array
from common.demo import FIX
from ..graph_transform import transform
from ..run import demo, plan, search_boundary, stub


def execute(path, x):
    g = onnx.load(str(path)).graph
    w, b, v = [to_array(w).astype(float) for w in g.initializer]
    y = x @ w + b
    return (y / (1 + np.exp(-y))) @ v


def graph(tmp_path):
    return dict(graph_path=str(FIX / "graph.onnx"), out=tmp_path, input_spec={"L": 16})


def test_equivalence(tmp_path):
    g = graph(tmp_path)
    x = np.random.default_rng(42).normal(size=(16, 4))
    ref = execute(g["graph_path"], x)
    candidate = transform(g, "all", "tp", 2)
    assert candidate["communication"]["bytes"] == 128
    paths = candidate["rank_graph_paths"]
    assert len(paths) == 2 and list(onnx.load(paths[0]).graph.initializer[0].dims) == [
        4,
        4,
    ]
    assert np.allclose(sum(execute(path, x) for path in paths), ref)
    cp = transform(g, "all", "cp", 2)
    assert np.allclose(
        np.concatenate(
            [
                execute(path, z)
                for path, z in zip(cp["rank_graph_paths"], np.split(x, 2))
            ]
        ),
        ref,
    )


def test_illegal(tmp_path):
    g = graph(tmp_path)
    assert transform(g, "all", "tp", 3)["structural_status"] == "unsupported_template"
    model = onnx.load(g["graph_path"])
    model.graph.node[2].op_type = "Relu"
    path = str(tmp_path / "other.onnx")
    onnx.save(model, path)
    assert (
        transform(dict(g, graph_path=path), "all", "cp", 2)["structural_status"]
        == "unsupported_template"
    )


def test_ranges(tmp_path):
    devices = demo(
        dict(limits={"A": [40, 70, 90, 100], "B": [50, 40, 60, 80]}, slo_us=55),
        tmp_path,
    )["devices"]
    assert [(i["max"], i["p"]) for i in devices["A"]["intervals"]] == [
        (40, 1),
        (70, 2),
        (90, 4),
        (100, 8),
    ]
    assert devices["B"]["rows"][-1]["p"] is None
    assert devices["B"]["rows"][51]["p"] == 4
    assert min(r["length"] for r in devices["A"]["boundaries"]["A-tp-2"]["rows"]) == 41


def test_selection(tmp_path):
    def predict(c, n):
        return stub(100 if c["p"] == 1 else 5 if c["strategy"] == "tp" else 3)

    rows = plan(
        graph(tmp_path), [dict(device_id="a")], [3, 4], 55, predict, search_boundary
    )["devices"]["a"]["rows"]
    assert [r["strategy"] for r in rows] == ["tp", "cp"]
