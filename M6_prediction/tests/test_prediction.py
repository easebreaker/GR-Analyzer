import pytest
from ..run import example, predict_graph
from ..aggregation import aggregate


def test_paths():
    g, r, m, c = example()
    for mode, rules, n in [
        ("kernel", r, 6),
        ("direct", [], 0),
        ("auto", r, 6),
        ("kernel", r[:-1], 4),
    ]:
        p = predict_graph(g, rules, m, c, mode)
        assert len(p["kernels"]) == n
        assert p["e2e_us"] == pytest.approx(29)
        assert p["safe_e2e_us"] == pytest.approx(31.9)
        assert [s["latency_us"] for s in p["stages"]] == pytest.approx([12, 14])
    nodes = p["nodes"]
    assert (
        aggregate([dict(nodes[0], domain_status="extrapolated"), *nodes[1:]], c)[
            "domain_status"
        ]
        == "extrapolated"
    )
    assert aggregate(nodes + [dict(x, rank=1) for x in nodes], c)[
        "e2e_us"
    ] == pytest.approx(29)
    with pytest.raises(ValueError):
        aggregate(nodes * 2, c)
    with pytest.raises(ValueError):
        predict_graph(g, r, m, c, "invalid")
