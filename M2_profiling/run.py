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
    parser.add_argument("--format")
    parser.add_argument("--context")
    args = parser.parse_args()
    source = args.input or FIX / "profile.json"
    from .parser import parse_profile

    result = parse_profile(
        source,
        read(args.context) if args.context else {},
        read(args.format) if args.format else {},
    )
    metrics = {
        "events": len(result["kernel_events"]),
        "sum_known_us": sum(e["duration_us"] or 0 for e in result["kernel_events"]),
    }
    from operator_registry.run import analyze

    metrics["operator_coverage"] = analyze(result)["metrics"]
    warnings = result["warnings"]
    report(
        args.out,
        result,
        source,
        start,
        args.demo or result["context"].get("synthetic", False),
        metrics,
        warnings,
    )


if __name__ == "__main__":
    main()
