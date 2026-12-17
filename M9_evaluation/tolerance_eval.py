from statistics import mean


def tolerance(pairs, slo):
    valid = [(p, t) for p, t in pairs if "safe_latency_us" in p]
    if not valid:
        return {}
    out = dict(
        tolerance_coverage=mean(
            p["safe_latency_us"] + 1e-9 >= t["latency_us"] for p, t in valid
        ),
        extra_us=mean(p["safe_latency_us"] - p["latency_us"] for p, t in valid),
    )
    if slo is not None:
        selected = [t for p, t in valid if p["safe_latency_us"] <= slo]
        out["slo_violation_rate"] = (
            mean(t["latency_us"] > slo for t in selected) if selected else None
        )
    return out
