import pytest
from ..run import stub, search_boundary, rank_bottlenecks


def test_limits():
    r = search_boundary(stub, range(1, 101), 55, {})
    assert (r["safe_max"], r["nominal_max"]) == (40, 45)
    assert r["feasibility_status"] == "latency_only"
    assert search_boundary(stub, [1, 2], 1, {})["safe_max"] is None
    assert search_boundary(stub, [1, 2], 55, {})["continuous_prefix_max"] == 2


def test_holes():
    r = search_boundary(lambda l: stub(100 if l == 4 else l), [2, 4, 6, 8], 55, {})
    assert r["valid_intervals"] == [[2, 2], [6, 8]] and r["continuous_prefix_max"] == 2
    r = search_boundary(
        lambda l: dict(stub(l), calibration_status="uncalibrated"),
        [1],
        55,
        {"allow_estimates": True},
    )
    assert r["safe_max"] is None and r["feasibility_status"] == "validation_required"
    with pytest.raises(ValueError):
        search_boundary(stub, [-1], 55, {})


def test_growth():
    assert (
        rank_bottlenecks(dict(stub(2), previous_stages=stub(1)["stages"]))[0][
            "growth_us"
        ]
        == 1
    )
