import argparse, time
from pathlib import Path
from common.io import read, report
from common.demo import FIX
from M7_boundary.run import stub
from M7_boundary.boundary_search import search_boundary
from .planner import plan


def demo(data, out):
    def predict(candidate, length):
        limit = data["limits"][candidate["device_id"]][
            [1, 2, 4, 8].index(candidate["p"])
        ]
        return dict(
            stub(length),
            e2e_us=length * 0.9 * 55 / limit,
            safe_e2e_us=length * 55 / limit,
        )

    return plan(
        dict(graph_path=str(FIX / "graph.onnx"), input_spec={"L": 16}),
        [dict(device_id=d, out=out) for d in data["limits"]],
        range(1, 101),
        data["slo_us"],
        predict,
        search_boundary,
    )


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--input")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    source = args.input or str(Path(__file__).parent / "examples/demo.json")
    data = read(source)
    if args.demo:
        result = demo(data, args.out)
    else:

        def predict(candidate, length):
            return data["predictions"][candidate["candidate_id"]][str(length)]

        result = plan(
            data["graph"],
            [dict(hw, out=args.out) for hw in data["hardware_candidates"]],
            data["lengths"],
            data["slo_us"],
            predict,
            search_boundary,
        )
    devices = result["devices"]
    report(
        args.out,
        result,
        source,
        start,
        args.demo or data.get("synthetic", False),
        metrics={k: len(d["intervals"]) for k, d in devices.items()},
        warnings=["analysis_only"] + [e for d in devices.values() for e in d["errors"]],
    )


if __name__ == "__main__":
    main()
