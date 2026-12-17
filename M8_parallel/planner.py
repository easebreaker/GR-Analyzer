from common.schemas import VERSION
from M7_boundary.boundary_search import legal_lengths
from .graph_transform import transform


def intervals(rows):
    groups = []
    for r in rows:
        key = {k: r[k] for k in ("p", "strategy", "status")}
        if groups and all(groups[-1][k] == v for k, v in key.items()):
            groups[-1]["max"] = r["length"]
        else:
            groups.append(dict(key, min=r["length"], max=r["length"]))
    return groups


def plan(graph, hardware_candidates, lengths, slo, predictor, boundary_search):
    grid = legal_lengths(lengths, slo)
    devices = {}
    for i, hw in enumerate(hardware_candidates):
        device = hw["device_id"]
        if device in devices:
            raise ValueError("duplicate device")
        best, scans, candidates, errors = {}, {}, {}, []
        uncertain = set()
        source = dict(graph, device_id=device)
        if hw.get("out"):
            from pathlib import Path

            source["out"] = Path(hw["out"]) / f"hardware_{i}"
        for p in (1, 2, 4, 8):
            remaining = [x for x in grid if x not in best]
            if not remaining:
                break
            for strategy in (
                ["serial"] if p == 1 else hw.get("strategies", ["tp", "cp"])
            ):
                eligible = [x for x in remaining if strategy != "cp" or x % p == 0]
                if not eligible:
                    continue
                candidate = transform(source, "all", strategy, p)
                cid = candidate["candidate_id"]
                candidates[cid] = candidate
                if candidate["structural_status"] != "valid":
                    errors.append(
                        dict(
                            candidate_id=cid,
                            reason=candidate.get("reason", "unsupported_template"),
                        )
                    )
                    continue

                def predict(length):
                    comm = candidate["communication"]
                    current = dict(
                        candidate,
                        local_L=length // p if strategy == "cp" else length,
                        communication=dict(
                            comm, bytes=length * comm["bytes_per_token"]
                        ),
                    )
                    return predictor(current, length)

                scans[cid] = boundary_search(
                    predict,
                    eligible,
                    slo,
                    dict(
                        candidate_id=cid,
                        run_id=candidate["run_id"],
                        allow_estimates=hw.get("allow_estimates", False),
                    ),
                )
                for row in scans[cid]["rows"]:
                    x = row["length"]
                    if row["status"] == "validation_required":
                        uncertain.add(x)
                    if row["status"] in ("latency_only", "analysis_only"):
                        if x not in best or row["safe_e2e_us"] < best[x]["safe_e2e_us"]:
                            best[x] = dict(
                                row, strategy=strategy, p=p, candidate_id=cid
                            )
        rows = [
            best.get(
                x,
                dict(
                    length=x,
                    strategy=None,
                    p=None,
                    status=(
                        "validation_required"
                        if x in uncertain
                        else "no_feasible_candidate"
                    ),
                    safe_e2e_us=None,
                ),
            )
            for x in grid
        ]
        devices[device] = dict(
            rows=rows,
            intervals=intervals(rows),
            boundaries=scans,
            candidates=candidates,
            errors=errors,
        )
    return dict(
        schema_version=VERSION,
        run_id=graph.get("run_id", "plan"),
        devices=devices,
        deployability_status="analysis_only",
    )
