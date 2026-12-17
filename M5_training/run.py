import argparse, time
from pathlib import Path
from common.demo import FIX, split
from common.io import read, write, report
from .trainer import train_models


def main():
    start = time.perf_counter()
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true")
    g.add_argument("--input", type=Path)
    p.add_argument("--split", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    src = a.input or FIX / "features.json"
    rows = read(src)
    store = train_models(rows, read(a.split) if a.split else split, {"out": a.out})
    write(a.out / "curves.csv", store["curves"])
    report(
        a.out,
        store,
        str(src),
        start,
        all(r["context"].get("synthetic", False) for r in rows),
        metrics={"models": len(store["models"])},
    )


if __name__ == "__main__":
    main()
