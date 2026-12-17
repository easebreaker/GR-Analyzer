import argparse, time
from pathlib import Path
from common.io import read, write, report
from common.demo import FIX


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile")
    args = parser.parse_args()
    if not args.demo and not args.profile:
        parser.error("--profile required")
    source = args.input or FIX / "graph.json"
    from .rule_builder import build_rules
    from .rule_applier import apply_rules
    from .coverage import coverage

    g = read(source)
    p = read(args.profile or FIX / "profile.json")
    records, rules = build_rules(g, p)
    specs, warnings = apply_rules(g, rules, p["context"])
    metrics = coverage(records, p)
    result = dict(
        records=records,
        rules=rules,
        specs=specs,
        coverage=metrics,
        unresolved_nodes=warnings,
    )
    report(
        args.out,
        result,
        source,
        start,
        args.demo or p["context"].get("synthetic", False),
        metrics,
        warnings,
    )


if __name__ == "__main__":
    main()
