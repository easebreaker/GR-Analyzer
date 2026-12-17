import time
from pipeline import args, load, infer, parse_graph
from common.io import report, read
from M9_evaluation.report import evaluate


def main():
    start = time.perf_counter()
    a, c = args("predict")
    if a.device:
        c["context"]["device_id"] = a.device
    spec = c["context"]["input_spec"]
    if a.length is not None:
        if a.length <= 0:
            raise ValueError("length must be positive")
        spec["L"] = a.length
    g = parse_graph(c["onnx"], spec, c["stages"])
    r = infer(g, c, load(a.knowledge, c), a.mode)
    if a.reference:
        actual = read(a.reference)
        ref = actual["context"]
        if any(
            ref.get(k) != r["context"].get(k)
            for k in (
                "input_spec",
                "device_id",
                "strategy",
                "execution_mode",
                "parallel_degree",
                "software_version",
                "graph_id",
                "synthetic",
                "model_id",
            )
        ):
            raise ValueError("reference context mismatch")
        base = dict(object_id="graph", granularity="e2e", context=ref)
        r["evaluation"] = evaluate(
            [dict(base, latency_us=r["e2e_us"], safe_latency_us=r["safe_e2e_us"])],
            [dict(base, latency_us=actual["e2e_us"])],
            {},
        )
    report(
        a.out,
        r,
        c["onnx"],
        start,
        c["synthetic"],
        {
            k: r[k]
            for k in (
                "coverage",
                "e2e_us",
                "safe_e2e_us",
                "fallback_counts",
                "domain_status",
            )
        },
        r["warnings"],
    )


if __name__ == "__main__":
    main()
