from common.demo import FIX, context
from common.io import read
from ..rule_builder import build_rules
from ..rule_applier import apply_rules
from ..coverage import coverage


def test_mapping():
    g, p = read(FIX / "graph.json"), read(FIX / "profile.json")
    records, rules = build_rules(g, p)
    assert coverage(records, p)["time_coverage"] == 1
    for n in g["nodes"]:
        for s in n["input_shapes"] + n["output_shapes"]:
            if s[0] == 16:
                s[0] = 32
    specs, missing = apply_rules(g, rules, context(32))
    assert len(specs) == 6 and specs[-1]["shapes"] == [[32, 4]] * 2 and not missing
    assert apply_rules(g, rules[:-1], context(32))[1] == ["n4"]
    assert not apply_rules(g, rules, dict(context(), device_id="new"))[0]


def test_ambiguous():
    g, p = read(FIX / "graph.json"), read(FIX / "profile.json")
    g["nodes"][1]["source_ids"].append("n0")
    assert build_rules(g, p)[0][0]["match_status"] == "ambiguous"
