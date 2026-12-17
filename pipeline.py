"""Shared CLI and inference. Paths in YAML are relative to working directory."""

import argparse, uuid, time, hashlib
from pathlib import Path
from common.io import read, write
from common.schemas import VERSION
from M1_graph.parser import parse_graph
from M3_mapping.rule_applier import apply_rules
from M5_training.trainer import load_store
from M6_prediction.predictor import predict_graph


def args(task):
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true")
    g.add_argument("--config")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--onnx")
    if task == "train":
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
    for key in ("stages", "hardware", "fallback"):
        if isinstance(c.get(key), str):
            c[key] = read(c[key])
    c.setdefault("synthetic", False)
    c["run_id"] = uuid.uuid4().hex
    a.out.mkdir(parents=True, exist_ok=True)
    return a, c


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(root, c):
    meta = read(root / "manifest.json")
    if meta["schema_version"] != VERSION or meta["synthetic"] != c["synthetic"]:
        raise ValueError("knowledge version or data type mismatch")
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
    same = meta["graph_hash"] == digest(g["graph_path"]) and all(
        ctx.get(key) == v for key, v in meta["execution"].items()
    )
    if same and margins.get(mode) != None and ctx.get("e2e_margin") is None:
        ctx.update(e2e_margin=margins[mode], e2e_calibrated=True)
    result = predict_graph(g, rules, store, ctx, mode)
    if (
        result["domain_status"] != "in_domain"
        or result["unresolved_nodes"]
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
    result.update(context=ctx, knowledge_run_id=meta["run_id"])
    return result
