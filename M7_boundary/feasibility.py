import math


def assess(pred, slo, allow_estimates=False):
    # One rounding step at the SLO (e.g. 1.1 * 50).
    slo = math.nextafter(slo, math.inf)
    nominal, safe = pred["e2e_us"], pred["safe_e2e_us"]
    if not (math.isfinite(safe) and 0 <= nominal <= safe):
        raise ValueError("invalid latencies")
    if pred.get("structural_status") != "valid":
        return "invalid"
    if pred.get("memory_feasible") is False:
        return "memory_exceeded"
    verified = (
        pred.get("calibration_status") == "calibrated"
        and pred.get("domain_status") == "in_domain"
        and pred.get("validation_status") in ("latency_only", "validated")
        and not pred.get("high_risk")
    )
    if not verified:
        return (
            "analysis_only"
            if allow_estimates and safe <= slo
            else "validation_required"
        )
    if safe > slo:
        return "slo_exceeded"
    return "latency_only"
