from common.schemas import VERSION
import math
from .feasibility import assess


def legal_lengths(lengths, slo):
    if not math.isfinite(slo) or slo <= 0:
        raise ValueError("SLO must be finite and positive")
    values = list(lengths)
    if not values or any(type(x) != int or x <= 0 for x in values):
        raise ValueError("need positive integer lengths")
    return sorted(set(values))


def search_boundary(predict_fn, lengths, slo_us, policy):
    """Scan every requested point. Intervals refer only to adjacent grid samples."""
    rows, intervals = [], []
    for length in legal_lengths(lengths, slo_us):
        prediction = predict_fn(length)
        status = assess(prediction, slo_us, policy.get("allow_estimates", False))
        if status == "latency_only":
            if rows and rows[-1]["status"] == "latency_only":
                intervals[-1][1] = length
            else:
                intervals.append([length, length])
        rows.append(
            dict(
                length=length,
                status=status,
                e2e_us=prediction["e2e_us"],
                safe_e2e_us=prediction["safe_e2e_us"],
            )
        )
    nominal = [
        r["length"]
        for r in rows
        if r["status"] in ("latency_only", "slo_exceeded")
        and r["e2e_us"] <= math.nextafter(slo_us, math.inf)
    ]
    uncertain = any(
        r["status"] in ("analysis_only", "validation_required") for r in rows
    )
    status = (
        "validation_required"
        if uncertain
        else "latency_only" if intervals else "infeasible"
    )
    return dict(
        schema_version=VERSION,
        run_id=policy.get("run_id", "scan"),
        candidate_id=policy.get("candidate_id", "serial"),
        valid_intervals=intervals,
        continuous_prefix_max=(
            intervals[0][1]
            if intervals and intervals[0][0] == rows[0]["length"]
            else None
        ),
        nominal_max=max(nominal, default=None),
        safe_max=intervals[-1][1] if intervals else None,
        reason=sorted({r["status"] for r in rows}),
        feasibility_status=status,
        rows=rows,
    )
