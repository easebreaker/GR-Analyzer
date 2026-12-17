from pathlib import Path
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
                # A static export can have different weights or topology for each L.
                # Keep per-length paths while M7 scans a single grid per strategy.
                fixed = source.get("paths_by_length")
                variants = {}
                for L in eligible if fixed else [None]:
                    local = source
                    if fixed:
                        local = dict(
                            source,
                            graph_path=fixed[L],
                            input_spec=dict(source["input_spec"], L=L),
                        )
                        if source.get("out"):
                            local["out"] = Path(source["out"]) / f"L{L}"
                    candidate = transform(local, "all", strategy, p)
                    cid = candidate["candidate_id"]
                    if candidate["structural_status"] != "valid":
                        errors.append(
                            dict(
                                candidate_id=cid,
                                length=L,
                                reason=candidate.get("reason", "unsupported_template"),
                            )
                        )
                    variants[L] = candidate
                candidates[cid] = (
                    candidate
                    if not fixed
                    else dict(candidate_id=cid, by_length=variants)
                )
                if not any(
                    v["structural_status"] == "valid" for v in variants.values()
                ):
                    continue

                def predict(length):
                    selected = variants[length if fixed else None]
                    if selected["structural_status"] != "valid":
                        return dict(
                            structural_status=selected["structural_status"],
                            e2e_us=None,
                            safe_e2e_us=None,
                        )
                    comm = selected["communication"]
                    current = dict(
                        selected,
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
