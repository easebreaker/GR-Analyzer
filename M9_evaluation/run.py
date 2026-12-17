import argparse, time
from pathlib import Path
from common.io import read
from .report import evaluate, save

if __name__ == "__main__":
    start = time.perf_counter()
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--input", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    path = args.input or Path(__file__).parent / "examples/input.json"
    d = read(path)
    save(
        args.out,
        evaluate(d["predictions"], d.get("ground_truth"), d.get("config", {})),
        path,
        start,
        d.get("synthetic", False),
    )
