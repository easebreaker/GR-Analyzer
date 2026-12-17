from copy import deepcopy
import pytest
from common.demo import FIX, context
from common.io import read
from ..coverage import coverage
from ..rule_builder import build_rules
from ..rule_applier import apply_rules


def blind():
    g, p = read(FIX / "graph.json"), read(FIX / "profile.json")
    for e in p["kernel_events"]:
        e.pop("correlation_id")
    return g, p


def test_masked_trace_recovers_exact_owners_and_order():
    g, p = blind()
    p["kernel_events"].reverse()
    before = deepcopy(p)
    records, rules = build_rules(g, p)
    truth = read(FIX / "profile.json")["kernel_events"]
    assert all(r["match_status"] == "inferred" for r in records)
    for r in records:
        assert r["event_ids"] == [
            e["event_id"] for e in truth if e["correlation_id"] == r["node_id"]
        ]
        assert "correlation_id" not in r["evidence"]
    assert "adjacent_cast" in records[-1]["evidence"]
    assert p == before
    metrics = coverage(records, p)
    assert metrics["time_coverage"] == 1 and metrics["confirmed_time_coverage"] == 0
    assert len(apply_rules(g, rules, context())[0]) == 6
    for key, value in [
        ("model_id", "other"),
        ("mapping_policy", "linked_only"),
        ("multi_stream", True),
    ]:
        assert not apply_rules(g, rules, dict(context(), **{key: value}))[0]


def test_mixed_links_and_partial_cast():
    g, p = blind()
    p["kernel_events"][0]["correlation_id"] = "n0"
    p["kernel_events"][4]["correlation_id"] = "n4"
    r, rules = build_rules(g, p)
    assert r[0]["match_status"] == "matched"
    assert r[-1]["match_status"] == "inferred" and len(r[-1]["event_ids"]) == 2
    assert "partial_correlation_id" in r[-1]["evidence"]
    assert rules[0]["status"] == "confirmed"
    assert rules[-1]["status"] == "inferred"


def test_opaque_profiler_ids():
    g, p = blind()
    for i, e in enumerate(p["kernel_events"]):
        e["correlation_id"] = 100 + min(i, 4)
    assert len(build_rules(g, p)[1]) == 5


def test_duplicate_or_conflicting_links_must_not_be_stolen():
    g, p = blind()
    p["kernel_events"][0]["correlation_id"] = "n1"
    r, _ = build_rules(g, p)
    assert not r[0]["event_ids"] and not r[1]["event_ids"]
    assert r[1]["reason"] == "conflicting_link"
    p["kernel_events"][1]["event_id"] = p["kernel_events"][0]["event_id"]
    with pytest.raises(ValueError, match="unique"):
        build_rules(g, p)


def repeated(dependent):
    g, p = blind()
    a = g["nodes"][2]
    a["dependencies"] = []
    b = dict(a, node_id="second", dependencies=["n2"] if dependent else [])
    g["nodes"] = [a, b]
    event = p["kernel_events"][2]
    p["kernel_events"] = [event, dict(event, event_id="later", start_us=20, end_us=23)]
    return g, p


def test_dependency_order_only_for_related_nodes():
    g, p = repeated(True)
    r, _ = build_rules(g, p)
    assert [s["event_ids"] for s in r] == [["L16-e2"], ["later"]]
    assert all("dependency_order" in s["evidence"] for s in r)
    g, p = repeated(False)
    r, rules = build_rules(g, p)
    assert not rules and all(s["match_status"] == "ambiguous" for s in r)
    assert len(r[0]["candidate_event_ids"]) == 2
    p["kernel_events"].pop()
    assert not build_rules(g, p)[1]


def test_incomplete_or_unreliable_evidence():
    g, p = blind()
    p["context"]["mapping_policy"] = "linked_only"
    assert not build_rules(g, p)[1]
    g, p = blind()
    p["kernel_events"][0]["shape"] = None
    p["kernel_events"][1]["dtype"] = "float32"
    r, _ = build_rules(g, p)
    assert not r[0]["event_ids"] and not r[1]["event_ids"]
    p["kernel_events"][0]["stream"] = 2
    assert not build_rules(g, p)[1]
    g, p = blind()
    p["kernel_events"][0]["end_us"] = 12
    assert not build_rules(g, p)[1]
    g, p = blind()
    p["context"]["graph_id"] = "other"
    assert not build_rules(g, p)[1]
