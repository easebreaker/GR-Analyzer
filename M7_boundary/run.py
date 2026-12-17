import argparse, time
from pathlib import Path
from common.io import read, report
from .boundary_search import search_boundary
from .bottleneck import rank_bottlenecks


def stub(length):
    return dict(
        e2e_us=10 + length,
        safe_e2e_us=1.1 * (10 + length),
        structural_status="valid",
        domain_status="in_domain",
        calibration_status="calibrated",
        validation_status="latency_only",
        stages=[dict(object_id="toy", latency_us=10 + length)],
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
        lengths = range(data["start"], data["stop"] + 1)
        predict = stub
    else:
        lengths = sorted(map(int, data["predictions"]))

        def predict(length):
            return data["predictions"][str(length)]

    result = search_boundary(predict, lengths, data["slo_us"], data.get("policy", {}))
    last = predict(lengths[-1])
    if "stages" in last:
        result["bottlenecks"] = rank_bottlenecks(
            dict(
                last,
                previous_stages=(
                    predict(lengths[-2]).get("stages", []) if len(lengths) > 1 else []
                ),
            )
        )
    report(
        args.out,
        result,
        source,
        start,
        args.demo or data.get("synthetic", False),
        metrics={"safe_max": result["safe_max"]},
        warnings=(
            result["reason"] if result["feasibility_status"] != "latency_only" else []
        ),
    )


if __name__ == "__main__":
    main()
