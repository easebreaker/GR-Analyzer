from common.demo import FIX
from ..parser import parse_profile


def test_sum():
    p = parse_profile(FIX / "profile.json", {}, {})
    assert (
        sum(e["duration_us"] for e in p["kernel_events"])
        + p["gap_us"]
        + p["boundary_us"]
        == p["e2e_us"]
        == 29
    )


def test_csv(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("rank,event_id,t\n1,a,20\n1,a,20\n2,a,2\n")
    events = parse_profile(p, {}, dict(unit="ms", aliases={"duration_us": "t"}))[
        "kernel_events"
    ]
    assert (
        len({e["event_id"] for e in events}) == 2 and events[0]["duration_us"] == 20000
    )
    p.write_text("count,total_time\n5,2\n")
    assert parse_profile(p, {}, {})["instance_mapping_unavailable"]
