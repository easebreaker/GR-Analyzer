import time
from pipeline import args, load, infer, load_graph
from M1_graph.sources import path_for
from M1_graph.parser import parse_graph
from common.io import report, write
from M6_prediction.aggregation import aggregate
from M7_boundary.boundary_search import search_boundary
from M7_boundary.bottleneck import rank_bottlenecks
from M8_parallel.planner import plan


def main():
    start = time.perf_counter()
    a, c = args("plan")
    k = load(a.knowledge, c)
    devices = {h["device_id"]: h for h in c["hardware"]}
    spec = dict(c["context"]["input_spec"], L=c["lengths"][0])
    graph = load_graph(c, spec)
    if c["graph_mode"] == "static":
        graph["paths_by_length"] = {L: path_for(c, L) for L in c["lengths"]}
    graph["run_id"] = c["run_id"]
    traces = []
    previous = {}

    def predict(candidate, L):
        device = candidate["device_id"]
        hw = devices[device]
        p = candidate["p"]
        rows = []
        for rank, path in enumerate(candidate["rank_graph_paths"]):
            local_spec = dict(spec, L=candidate["local_L"])
            local = (
                load_graph(c, local_spec)
                if p == 1
                else parse_graph(path, local_spec, c["stages"])
            )
            # Model isolated rank work with the serial reference context. No parallel calibration.
            r = infer(local, c, k, a.mode, device_id=device)
            rows.extend(dict(n, rank=rank) for n in r["nodes"])
        if p > 1:
            payload = candidate["communication"]["bytes"]
            bandwidth = hw.get("bytes_per_us")
            if payload and (not bandwidth or bandwidth <= 0):
                raise ValueError("positive communication bandwidth required")
            comm = 2 * (p - 1) / p * payload / bandwidth if payload else 0
            ctx = dict(
                r["context"], communication_us=comm, sync_us=hw.get("sync_us", 0)
            )
            ctx.pop("e2e_margin", None)
            r = aggregate(rows, ctx)
            r.update(
                calibration_status="uncalibrated",
                domain_status="parallel_proxy",
                validation_status="validation_required",
            )
            r["warnings"].append("serial rank proxy; no parallel calibration")
        r["previous_stages"] = previous.get(candidate["candidate_id"], [])
        previous[candidate["candidate_id"]] = r["stages"]
        traces.append(
            dict(
                candidate_id=candidate["candidate_id"],
                length=L,
                bottlenecks=rank_bottlenecks(r),
                **{
                    key: r[key]
                    for key in (
                        "e2e_us",
                        "safe_e2e_us",
                        "coverage",
                        "domain_status",
                        "warnings",
                        "overhead_us",
                    )
                },
            )
        )
        return r

    slo = a.slo_us if a.slo_us is not None else c["slo_us"]
    table = plan(
        graph,
        [dict(h, out=str(a.out / "ranks")) for h in c["hardware"]],
        c["lengths"],
        slo,
        predict,
        search_boundary,
    )
    table.update(
        graph_mode=c["graph_mode"], slo_us=slo, knowledge_run_id=k[-1]["run_id"]
    )
    write(a.out / "traces.json", traces)
    write(
        a.out / "strategies.csv",
        [
            dict(row, device_id=d)
            for d, obj in table["devices"].items()
            for row in obj["rows"]
        ],
    )
    report(
        a.out,
        table,
        c["static_onnx"] if c["graph_mode"] == "static" else c["onnx"],
        start,
        c["synthetic"],
        {d: obj["intervals"] for d, obj in table["devices"].items()},
        [
            "analysis_only: no memory or deployment validation",
            "parallel ranks estimated using serial models",
        ],
    )


if __name__ == "__main__":
    main()
