import json, math


def duration(value, scale):
    if value in ("", None):
        return None
    v = float(value) * scale
    if v < 0 or not math.isfinite(v):
        raise ValueError("invalid time")
    return v


def normalize(row, scale):
    e = dict(row)
    for k in ("duration_us", "start_us", "end_us"):
        e[k] = duration(e.get(k), scale)
    for k in ("rank", "stream"):
        e[k] = int(e[k]) if e.get(k) not in ("", None) else None
    for k in (
        "event_id",
        "kernel_type",
        "dtype",
        "core_type",
        "shape",
        "correlation_id",
    ):
        e[k] = e.get(k) if e.get(k) != "" else None
    if isinstance(e["shape"], str):
        e["shape"] = json.loads(e["shape"])
    if e["start_us"] != None and e["end_us"] != None:
        d = e["end_us"] - e["start_us"]
        if d < 0:
            raise ValueError("inverted event")
        if e["duration_us"] == None:
            e["duration_us"] = d
        elif not math.isclose(d, e["duration_us"], abs_tol=0.001):
            e["timing_inconsistent"] = True
    return e
