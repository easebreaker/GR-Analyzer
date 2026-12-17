import pytest
from M9_evaluation.report import evaluate
from common.io import read
from pathlib import Path


def test_metrics():
    d = read(Path(__file__).parents[1] / "examples/input.json")
    p, t = d["predictions"], d["ground_truth"]
    r = evaluate(p, t, d["config"])
    m = r["metrics"]["e2e"]
    assert (
        m["mae_us"] == 2
        and m["mape"] == pytest.approx(0.1)
        and m["tolerance_coverage"] == 2 / 3
    )
    assert r["boundary_absolute_error"] == 2
    assert evaluate(p, None, {})["metrics"] == {}
    t[0]["latency_us"] = 0
    assert evaluate(p, t, {})["metrics"]["e2e"]["mape_n"] == 2
    for key in ("object_id", "context"):
        with pytest.raises(ValueError):
            evaluate([dict(p[0], **{key: "other"})], t[:1], {})
