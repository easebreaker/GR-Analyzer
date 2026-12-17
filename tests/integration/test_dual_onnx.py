import subprocess
import sys

import numpy as np
import onnx
import pytest
from onnx.reference import ReferenceEvaluator

from common.demo import FIX, stages
from common.io import read
from M1_graph.examples.shape_gap import generate
from M1_graph.parser import parse_graph
from M1_graph.sources import load_graph
from pipeline import load


def cli(script, out, *args):
    subprocess.run(
        [sys.executable, script + ".py", "--out", str(out), *args], check=True
    )
    return read(out / "result.json")


def test_dual_mode(tmp_path):
    out = tmp_path / "comparison"
    r = cli("compare_onnx", out, "--demo")
    assert r["paired_lengths"] == 24
    assert all(not v for v in r["differences"].values())
    assert r["summary"]["static"]["files"] == 24
    assert r["summary"]["dynamic"]["files"] == 1
    for mode in ("static", "dynamic"):
        assert r["held_out"][mode]["kernel"]["mae_us"] < 1e-6
        assert r["held_out"][mode]["kernel"]["n"] == 2
    assert all(row["mapping_coverage"] == 1 for row in r["rows"])
    assert r["summary"]["dynamic"]["recovered"] == 96
    assert r["summary"]["static"]["exported_complete"] == 96
    knowledge = out / "static/knowledge"
    with pytest.raises(ValueError, match="graph_mode"):
        load(knowledge, read("configs/demo.yaml"))
    args = ["--demo", "--graph-mode", "static", "--knowledge", str(knowledge)]
    p = cli("predict", tmp_path / "pred", *args, "--length", "40")
    assert p["graph_path"].endswith("graph_40.onnx") and p["e2e_us"] == pytest.approx(
        68
    )
    assert p["validation_status"] == "validation_required"
    table = cli("plan", tmp_path / "plan", *args)["devices"]["cpu_sim"]
    assert {row["p"] for row in table["rows"]} == {1, 2, 4, 8}
    rank = table["candidates"]["cpu_sim-cp-2"]["by_length"]["48"]["rank_graph_paths"][0]
    g = parse_graph(rank, {"L": 24}, stages, mode="static")
    assert g["nodes"][0]["input_shapes"][0] == [24, 4]


def test_static_length_mismatch_and_missing():
    cfg = dict(
        graph_mode="static",
        static_onnx={16: str(FIX / "static/graph_16.onnx")},
        stages=stages,
    )
    with pytest.raises(FileNotFoundError, match="L=32"):
        load_graph(cfg, {"L": 32})
    cfg["static_onnx"][32] = cfg["static_onnx"][16]
    with pytest.raises(ValueError, match="fixed at 16"):
        load_graph(cfg, {"L": 32})
    with pytest.raises(ValueError, match="fixed length"):
        parse_graph(FIX / "graph.onnx", {"L": 16}, stages, mode="static")


def test_gap_has_equivalent_outputs(tmp_path):
    generate(tmp_path)
    cfg = tmp_path / "config.json"
    r = cli("compare_onnx", tmp_path / "out", "--config", str(cfg), "--shapes-only")
    assert r["summary"]["dynamic"]["missing"] == 2
    assert r["summary"]["static"]["missing"] == 0
    assert r["held_out"] == {}
    for L in (16, 32):
        x = np.random.default_rng(L).normal(size=(L, 4)).astype("float32")
        for name in ("L", L):
            m = onnx.load(str(tmp_path / f"graph_{name}.onnx"))
            actual = ReferenceEvaluator(m).run(None, {"X": x})[0]
            np.testing.assert_allclose(actual, np.maximum(x, 0))
        assert any(d["node_id"] == "reshape" for d in r["differences"][str(L)])
    (tmp_path / "graph_16.onnx").unlink()
    r = cli("compare_onnx", tmp_path / "partial", "--config", str(cfg), "--shapes-only")
    assert r["paired_lengths"] == 1 and "error" in r["rows"][0]


def test_named_axis_and_batched_static(tmp_path):
    m = onnx.load(str(FIX / "graph.onnx"))
    for v in [m.graph.input[0], m.graph.output[0]]:
        v.type.tensor_type.shape.dim[0].dim_param = "sequence"
    path = tmp_path / "named.onnx"
    onnx.save(m, str(path))
    cfg = dict(
        graph_mode="dynamic",
        onnx=str(path),
        stages=stages,
        length_axis={"input": "X", "axis": 0},
    )
    g = load_graph(cfg, {"L": 33})
    assert g["nodes"][-1]["output_shapes"] == [[33, 4]]
    with pytest.raises(ValueError, match="conflicting"):
        load_graph(cfg, {"L": 16, "sequence": 32})
    for v in [m.graph.input[0], m.graph.output[0]]:
        del v.type.tensor_type.shape.dim[:]
        for d in (2, 16, 4):
            v.type.tensor_type.shape.dim.add(dim_value=d)
    onnx.save(m, str(path))
    g = parse_graph(
        path, {"L": 16}, stages, mode="static", length_axis={"input": "X", "axis": 1}
    )
    assert g["nodes"][-1]["output_shapes"] == [[2, 16, 4]]
