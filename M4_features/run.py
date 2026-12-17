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
    from .extractor import extract_op_features, extract_kernel_features

    g = read(source)
    p = read(args.profile or FIX / "profile.json")
    g["context"] = p["context"]
    result = extract_op_features(g) + extract_kernel_features(
        p["kernel_events"], p["context"]
    )
    metrics = {"rows": len(result)}
    warnings = [r["object_id"] for r in result if r["missing_features"]]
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
