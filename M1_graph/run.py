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
    parser.add_argument("--stages")
    parser.add_argument("--length", type=int, default=16)
    args = parser.parse_args()
    source = args.input or FIX / "graph.onnx"
    from .parser import parse_graph
    from common.demo import stages

    result = parse_graph(
        source,
        {"L": args.length},
        read(args.stages) if args.stages else stages if args.demo else {},
    )
    write(args.out / "graph.json", result)
    write(args.out / "nodes.csv", result["nodes"])
    metrics = {"nodes": len(result["nodes"])}
    warnings = result["unresolved_shapes"]
    report(args.out, result, source, start, args.demo, metrics, warnings)


if __name__ == "__main__":
    main()
