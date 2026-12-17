import pytest
from common.io import read, write
from common.demo import FIX, context, split
from operator_registry import lookup, Registry
from operator_registry.registry import ROOT
from operator_registry.run import analyze
from operator_registry.build import parse_file, scan_opp, build
from M2_profiling.parser import parse_profile
from M3_mapping.rule_builder import build_rules
from M4_features.extractor import extract_kernel_features
from M5_training.trainer import train_models, load_store
from M6_prediction.model_resolver import resolve_and_predict


def test_demo():
    r = analyze(read(ROOT / "examples/profile.json"))
    m = r["metrics"]
    assert m["name_coverage"]["count"] == m["category_coverage"]["count"] == 10
    assert m["unknown_ratio"]["count"] == 1
    assert m["extractor_coverage"]["count"] == 8
    assert m["category_coverage"]["time_weighted"] is None
    assert [i["category"] for i in r["rows"]] == [
        "Matrix",
        "Matrix",
        "Elementwise",
        "Elementwise",
        "Movement",
        "Movement",
        "Indexing",
        "Communication",
        "Reduction",
        "Composite",
        "Unknown",
    ]
    for item in r["rows"][:-1]:
        source = item["sources"][0]
        assert len(source["revision"]) == 40 and source["path"]
    assert lookup("GatherV2")["knowledge_cards"][0]["mentions"] == ["aclnnGatherV3"]
    assert lookup("ResizeNearestNeighborV2")["official_category"] == "image"


def test_identity():
    assert lookup(" mat_mul_v3 ")["match"] == "alias"
    assert lookup("matmulv3")["standard_name"] == "MatMulV3"
    assert lookup("MatMulV3", "kernel")["standard_name"] is None
    assert lookup("MatMulV3", "aclnn")["standard_name"] is None
    assert lookup("aclnnGatherV3")["standard_name"] == "aclnnGatherV3"
    assert lookup("HcclAllReduce")["name_kind"] == "hccl_api"
    assert lookup("HcomAllReduce")["name_kind"] == "cann_op"
    assert lookup("AllReduce")["name_kind"] == "collective"
    assert lookup("BatchMatMulV99")["standard_name"] is None
    assert lookup("flash_attention_score", "directory")["name_kind"] == "directory"


def test_coverage_counts_duplicates_and_excludes_missing():
    rows = [
        dict(name="Mul", duration_us=1),
        dict(name="Mul", duration_us=2),
        dict(name="UnknownOp", duration_us=7),
        dict(name="Swish"),
    ]
    m = analyze(rows)["metrics"]
    assert m["name_coverage"]["instances"] == 0.75
    assert m["category_coverage"]["time_weighted"] == 0.3
    assert m["unknown_ratio"]["time_weighted"] == 0.7
    assert m["timed_instances"] == 3
    assert analyze([])["metrics"]["name_coverage"]["instances"] is None
    assert (
        analyze([dict(name="Mul", duration_us=0)])["metrics"]["name_coverage"][
            "time_weighted"
        ]
        is None
    )
    for y in [float("nan"), -1, float("inf")]:
        with pytest.raises(ValueError):
            analyze([dict(name="Mul", duration_us=y)])


def test_source_format_and_hash(tmp_path):
    op = list(
        parse_file(
            "sample",
            "math/x/op_host/x_def.cpp",
            '// OP_ADD(Ignore);\nOP_ADD(X); AddConfig("test", c);',
        )
    )
    assert len(op) == 1 and op[0]["platforms"] == ["test"]
    card = list(
        parse_file(
            "cannbot-knowledge",
            "k.md",
            "---\ntype: Operator\ntitle: Test case\nplatforms: [test]\nsources: []\n---\n",
        )
    )
    assert card[0]["platforms"] == ["test"]
    (tmp_path / "sample").mkdir()
    (tmp_path / "sample/test").write_text("invalid")
    with pytest.raises(ValueError, match="hash mismatch"):
        build(tmp_path, {"sample": {"paths": {"test": "wrong"}}})


def test_local_opp_is_quarantined(tmp_path):
    write(
        tmp_path / "aic-test-ops-info.json",
        {"ExampleOnly": {"input0": {}, "opFile": {"value": "sample"}}},
    )
    (row,) = scan_opp(tmp_path, "test-only")
    assert row["status"] == "candidate" and row["revision"] == "test-only"
    assert lookup("ExampleOnly")["match"] == "unknown"


def test_m2_and_m3_do_not_infer_kernel_identities(tmp_path):
    p = read(FIX / "profile.json")
    p["context"]["synthetic"] = False
    write(tmp_path / "trace.json", p)
    p = parse_profile(tmp_path / "trace.json", {}, {})
    assert p["kernel_events"][0]["operator"]["match"] == "unknown"
    assert not build_rules(read(FIX / "graph.json"), p)[1]
    p = parse_profile(tmp_path / "trace.json", {}, dict(name_kind="cann_op"))
    assert p["kernel_events"][0]["operator"]["category"] == "Matrix"


def test_binding_requires_evidence_and_scope(tmp_path):
    rules = read(ROOT / "rules.yaml")
    target = tmp_path / "rules.json"
    entry = dict(
        name="private_test",
        category="Elementwise",
        device_id="test",
        software_version="1",
        onnx_op="Mul",
    )
    rules["kernel_bindings"] = [entry]
    write(target, rules)
    with pytest.raises(ValueError):
        Registry(rules=target)
    entry["evidence"] = "unit test only"
    write(target, rules)
    reg = Registry(rules=target)
    ctx = dict(device_id="test", software_version="1")
    assert reg.lookup("private_test", "kernel", ctx)["category"] == "Elementwise"
    assert (
        reg.lookup("private_test", "kernel", dict(ctx, software_version="2"))[
            "category"
        ]
        == "Unknown"
    )
    assert reg.mapping_pairs(ctx) == {"Mul": "private_test"}


def extract(name, shape):
    return extract_kernel_features(
        [dict(kernel_type=name, event_id="sample", shape=shape, dtype="float16")],
        context(),
    )[0]


def test_features():
    assert (
        extract("batch_mat_mul_v2", [[2, 3, 4], [4, 5], [2, 3, 5]])["features"]["flops"]
        == 240
    )
    assert extract("ConcatD", [[3], [2], [5]])["features"]["logical_bytes"] == 20
    assert extract("GatherV2", [[2, 4], [3], [3, 4]])["features"]["index_count"] == 3
    assert extract("Swish", [[4], [4]])["features"]["numel"] == 4
    assert extract("AllReduce", [[3, 4]])["features"]["message_bytes"] == 24
    for name in ("ReduceSum", "FlashAttentionScore"):
        r = extract(name, [[4], [4]])
        assert r["extractor"] is None and "workload" in r["missing_features"]


def test_prediction_fallback_and_no_candidate_promotion(tmp_path):
    rows = [r for r in read(FIX / "features.json") if r["signature"] == "MatMulV3"]
    candidate = dict(
        rows[0],
        signature="TrialGemmV20",
        category="Matrix",
        classification_status="candidate",
    )
    store = train_models(rows + [candidate], split, {"out": tmp_path})
    assert not any(m["signature"] == "TrialGemmV20" for m in store["models"])
    assert lookup("TrialGemmV20")["candidate_categories"] == ["Matrix"]
    assert (
        resolve_and_predict(candidate, candidate["features"], context(), store)[
            "model_source"
        ]
        == "op_upperlimit"
    )
    for op, level in [
        ("mat_mul_v3", "L1"),
        ("BatchMatMulV2", "L2"),
        ("UnknownOp", "L3"),
    ]:
        row = extract(op, [[16, 4], [4, 8], [16, 8]])
        assert (
            resolve_and_predict(row, row["features"], context(), store)[
                "fallback_level"
            ]
            == level
        )
    write(tmp_path / "store.json", dict(store, registry_version="old"))
    with pytest.raises(ValueError, match="registry"):
        load_store(tmp_path)


def test_reviewed_kernel_path_does_not_merge_api(tmp_path, monkeypatch):
    from operator_registry import registry

    rules = read(ROOT / "rules.yaml")
    rules["kernel_bindings"] = [
        dict(
            name="Mul",
            category="Elementwise",
            device_id="cpu_sim",
            software_version="1",
            evidence="test fixture only",
            onnx_op="Mul",
        )
    ]
    path = tmp_path / "bindings.json"
    write(path, rules)
    monkeypatch.setenv("GR_OPERATOR_RULES", str(path))
    registry.cache_clear()
    try:
        g, p = read(FIX / "graph.json"), read(FIX / "profile.json")
        p["context"]["synthetic"] = False
        _, registered = build_rules(g, p)
        assert len(registered) == 1 and registered[0]["source_signature"]["op"] == "Mul"
        p["kernel_events"][3]["name_kind"] = "aclnn"
        assert not build_rules(g, p)[1]
    finally:
        registry.cache_clear()
