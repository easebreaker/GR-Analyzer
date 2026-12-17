"""Shared CLI and inference. Paths in YAML are relative to working directory."""

import argparse, uuid, time, hashlib
from pathlib import Path
from common.io import read
from common.schemas import VERSION
from M1_graph.sources import load_graph
from M5_training.trainer import load_store
from M6_prediction.predictor import predict_graph


def args(task):
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true")
    g.add_argument("--config")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--onnx")
    p.add_argument("--static-onnx", help="Static file pattern with {L}")
    if task != "compare":
        p.add_argument("--graph-mode", choices=["dynamic", "static"])
    if task == "compare":
        p.add_argument("--shapes-only", action="store_true")
    if task in ("train", "compare"):
        p.add_argument("--profiles", nargs="+")
    else:
        p.add_argument("--knowledge", required=True, type=Path)
        p.add_argument("--mode", choices=["kernel", "direct", "auto"], default="kernel")
    if task == "predict":
        p.add_argument("--length", type=int)
        p.add_argument("--device")
        p.add_argument("--reference")
    if task == "plan":
        p.add_argument("--slo-us", type=float)
    a = p.parse_args()
    c = read(a.config or "configs/demo.yaml")
    if a.onnx:
        c["onnx"] = a.onnx
    if a.static_onnx:
        c["static_onnx"] = a.static_onnx
    if getattr(a, "graph_mode", None):
        c["graph_mode"] = a.graph_mode
    c.setdefault("graph_mode", "dynamic")
    if task != "compare" and c["graph_mode"] == "static" and a.onnx:
        p.error("static mode uses --static-onnx with a {L} pattern, not --onnx")
    for key in ("stages", "hardware", "fallback"):
        if isinstance(c.get(key), str):
            c[key] = read(c[key])
    c.setdefault("synthetic", False)
    c["run_id"] = uuid.uuid4().hex
    a.out.mkdir(parents=True, exist_ok=True)
    return a, c


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(root, c):
    meta = read(root / "manifest.json")
    if meta["schema_version"] != VERSION or meta["synthetic"] != c["synthetic"]:
        raise ValueError("knowledge version or data type mismatch")
    if meta.get("graph_mode", "dynamic") != c["graph_mode"]:
        raise ValueError("knowledge graph_mode mismatch")
    for name in ["rules.json", "performance_models/store.json", "tolerance.json"]:
        if digest(root / name) != meta["hashes"][name]:
            raise ValueError("knowledge file mismatch")
    return (
        read(root / "rules.json")["rules"],
        load_store(root / "performance_models"),
        read(root / "tolerance.json")["paths"],
        meta,
    )


def infer(g, c, k, mode, **options):
    rules, store, margins, meta = k
    ctx = {
        "gap_us": 0,
        "boundary_us": 0,
        "communication_us": 0,
        "sync_us": 0,
        **c.get("fallback", {}),
        **c["context"],
        **options,
        "synthetic": c["synthetic"],
        "input_spec": g["input_spec"],
        "graph_id": g["graph_id"],
        "run_id": c["run_id"],
    }
    expected = (
        meta.get("graph_hash")
        if c["graph_mode"] == "dynamic"
        else meta["graph_hashes"].get(str(g["input_spec"]["L"]))
    )
    same = expected == digest(g["graph_path"]) and all(
        ctx.get(key) == v for key, v in meta["execution"].items()
    )
    if same and margins.get(mode) != None and ctx.get("e2e_margin") is None:
        ctx.update(e2e_margin=margins[mode], e2e_calibrated=True)
    result = predict_graph(g, rules, store, ctx, mode)
    if (
        g["unresolved_shapes"]
        or result["domain_status"] != "in_domain"
        or result["unresolved_nodes"]
        or result["inferred_nodes"]
        or result["coverage"] < 1
    ):
        if ctx.pop("e2e_calibrated", False):
            ctx.pop("e2e_margin", None)
            result = predict_graph(g, rules, store, ctx, mode)
        same = False
    if not same or margins.get(mode) == None:
        result.update(
            calibration_status="uncalibrated", validation_status="validation_required"
        )
        result["warnings"].append("E2E path requires validation")
    result.update(
        context=ctx,
        knowledge_run_id=meta["run_id"],
        graph_mode=c["graph_mode"],
        graph_path=g["graph_path"],
        shape_stats=g["shape_stats"],
        unresolved_shapes=g["unresolved_shapes"],
    )
    return result
