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
    parser.add_argument(
        "--mask-links",
        action="store_true",
        help="Mask all correlation IDs in memory for a blind comparison",
    )
    parser.add_argument(
        "--linked-only", action="store_true", help="Disable automatic inference"
    )
    args = parser.parse_args()
    if not args.demo and not args.profile:
        parser.error("--profile required")
    source = args.input or FIX / "graph.json"
    from .rule_builder import build_rules
    from .rule_applier import apply_rules
    from .coverage import coverage

    g = read(source)
    p = read(args.profile or FIX / "profile.json")
    if args.mask_links:
        baseline = build_rules(
            g, dict(p, context=dict(p["context"], mapping_policy="linked_only"))
        )[0]
        for e in p["kernel_events"]:
            e["correlation_id"] = None
    if args.linked_only:
        p["context"]["mapping_policy"] = "linked_only"
    records, rules = build_rules(g, p)
    specs, warnings = apply_rules(g, rules, p["context"])
    metrics = coverage(records, p)
    if args.mask_links:
        comparable = [
            (a, b)
            for a, b in zip(baseline, records)
            if a["match_status"] == "matched" and b["match_status"] == "inferred"
        ]
        metrics["blind_reference_nodes"] = sum(
            r["match_status"] == "matched" for r in baseline
        )
        metrics["blind_compared"] = len(comparable)
        metrics["blind_exact"] = sum(
            a["event_ids"] == b["event_ids"] for a, b in comparable
        )
    result = dict(
        records=records,
        links_masked=args.mask_links,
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
        warnings
        + (
            ["inferred mappings require validation"]
            if metrics["inferred_nodes"]
            else []
        ),
    )


if __name__ == "__main__":
    main()
