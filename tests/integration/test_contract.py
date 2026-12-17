from common.demo import FIX, split
from common.io import read


def test_fixture():
    p = read(FIX / "profile.json")
    assert (
        sum(e["duration_us"] for e in p["kernel_events"])
        == read(FIX / "expected.json")["kernel_us"]
    )
    assert len(set(sum(split.values(), []))) == 12
