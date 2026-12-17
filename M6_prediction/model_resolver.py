from common.schemas import VERSION
from .fallback.dispatcher import dispatch
from .fallback.extrapolation import in_domain
from .tolerance.estimator import estimate
from .tolerance.uncertainty import check


def resolve_and_predict(object, features, context, store=None):
    store = context.get("model_store", {}) if store is None else store
    m, v, level, source = dispatch(object, features, context, store)
    if check(v) == 0:
        raise ValueError("zero estimate")
    domain = (
        "unknown"
        if not m
        else "in_domain" if in_domain(m, features, context) else "extrapolated"
    )
    margin = None
    if level == "L1" and domain == "in_domain":
        margin = store["tolerance"].get(m["model_id"])
    d = estimate(v, context, margin)
    errors = m["metrics"]["cv_mae_us"] if m else {}
    return dict(
        run_id=context["run_id"],
        schema_version=VERSION,
        object_id=object["object_id"],
        granularity=object["granularity"],
        latency_us=v,
        tolerance_us=d,
        safe_latency_us=check(v + d),
        model_source=source,
        model_id=m["model_id"] if m else None,
        cv_mae_us=min(errors.values(), default=None),
        fallback_level=level,
        domain_status=domain,
        calibration_status="calibrated" if margin is not None else "uncalibrated",
        assumptions=[] if level == "L1" else [source],
        warnings=[] if margin is not None else ["uncalibrated", domain],
    )
