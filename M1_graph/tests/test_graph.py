from common.demo import FIX, stages
from ..parser import parse_graph
import onnx, pytest


def test_dynamic():
    a, b = [
        parse_graph(FIX / "graph.onnx", {"L": L}, stages)["nodes"] for L in (16, 32)
    ]
    assert len(a) == 5 and a[0]["input_shapes"] == [[16, 4], [4, 8]]
    assert b[0]["output_shapes"] == [[32, 8]]
    assert [n["dependencies"] for n in a] == [n["dependencies"] for n in b]
    assert [n["stage_id"] for n in b] == list("AABBB")
    assert parse_graph(FIX / "graph.onnx", {}, stages)["unresolved_shapes"]


def test_bad(tmp_path):
    model = onnx.load(str(FIX / "graph.onnx"))
    model.graph.node[1].name = "n0"
    p = tmp_path / "g.onnx"
    onnx.save(model, str(p))
    assert len({n["node_id"] for n in parse_graph(p, {}, stages)["nodes"]}) == 5
    model.graph.node[0].input[0] = "missing"
    onnx.save(model, str(p))
    with pytest.raises(onnx.checker.ValidationError):
        parse_graph(p, {}, stages)


def test_custom(tmp_path):
    model = onnx.load(str(FIX / "graph.onnx"))
    model.graph.node[2].domain = "custom"
    model.opset_import.extend([onnx.helper.make_opsetid("custom", 1)])
    p = tmp_path / "c.onnx"
    onnx.save(model, str(p))
    assert parse_graph(p, {"L": 16}, stages)["unresolved_shapes"]
