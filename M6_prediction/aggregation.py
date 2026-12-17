from collections import Counter
from .tolerance.propagation import propagate
from .tolerance.uncertainty import check
from common.schemas import VERSION


def combine(key, level, rows):
    first = rows[0]
    errors = [r.get("cv_mae_us") for r in rows]
    value = sum(r["latency_us"] for r in rows)
    delta = sum(r["tolerance_us"] for r in rows)
    return dict(
        run_id=first["run_id"],
        schema_version=VERSION,
        object_id=key,
        granularity=level,
        latency_us=value,
        tolerance_us=delta,
        safe_latency_us=value + delta,
        cv_mae_us=None if None in errors else sum(errors),
        model_source="sum_" + first["granularity"],
        fallback_level=max(r["fallback_level"] for r in rows),
        domain_status=max(
            (r["domain_status"] for r in rows),
            key=("in_domain", "extrapolated", "unknown").index,
        ),
        calibration_status=max(r["calibration_status"] for r in rows),
        warnings=sorted(set(w for r in rows for w in r["warnings"])),
        assumptions=["serial"],
    )


def aggregate(results, execution_contract):
    c = execution_contract
    if not results:
        raise ValueError("no results")
    # Each rank is serial within a stage. Stage barriers synchronize ranks.
    ids = set()
    stages = {}
    for r in results:
        key = (r.get("rank", 0), r["object_id"])
        if key in ids:
            raise ValueError("duplicate result")
        ids.add(key)
        stages.setdefault(r.get("stage_id"), {}).setdefault(key[0], []).append(r)
    paths = []
    for name, ranks in stages.items():
        totals = [combine(name, "stage", rows) for rows in ranks.values()]
        path = combine(name, "stage", sum(ranks.values(), []))
        path.update(
            model_source="stage_barrier",
            latency_us=max(t["latency_us"] for t in totals),
            safe_latency_us=max(t["safe_latency_us"] for t in totals),
        )
        path["tolerance_us"] = path["safe_latency_us"] - path["latency_us"]
        paths.append(path)
    summary = combine("graph", "e2e", paths)
    overhead = sum(
        check(c.get(k, 0))
        for k in ("gap_us", "boundary_us", "communication_us", "sync_us")
    )
    total = summary["latency_us"] + overhead
    safe = propagate(total, summary["tolerance_us"], c)
    calibrated = summary["calibration_status"] == "calibrated"
    if c.get("e2e_margin") is not None:
        calibrated = (
            bool(c.get("e2e_calibrated"))
            and summary["fallback_level"] == "L1"
            and summary["domain_status"] == "in_domain"
        )
    warnings = summary["warnings"]
    if c.get("overlap") or c.get("multi_stream"):
        warnings.append("overlap unresolved")
        calibrated = False
    if not calibrated:
        warnings.append("uncalibrated path")
    return dict(
        run_id=c.get("run_id", summary["run_id"]),
        schema_version=VERSION,
        nodes=results,
        stages=paths,
        kernels=[],
        e2e_us=total,
        safe_e2e_us=safe,
        overhead_us=overhead,
        coverage=sum(r["fallback_level"] == "L1" for r in results) / len(results),
        fallback_counts=dict(Counter(r["fallback_level"] for r in results)),
        structural_status="valid",
        validation_status="latency_only" if calibrated else "validation_required",
        calibration_status="calibrated" if calibrated else "uncalibrated",
        domain_status=summary["domain_status"],
        warnings=warnings,
    )
