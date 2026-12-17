import math

FIELDS = (
    "device_id",
    "execution_mode",
    "software_version",
    "parallel_degree",
    "strategy",
    "dtype",
    "synthetic",
)


def environment(c):
    return {k: c.get(k) for k in FIELDS}


def length(row):
    return row["context"]["input_spec"]["L"]


def partition(rows, config):
    lookup = {}
    for name in ("train", "calibration", "test"):
        for L in config[name]:
            if L in lookup:
                raise ValueError("overlapping splits")
            lookup[L] = name
    result = []
    for r in rows:
        if r.get("label_us") is None:
            continue
        if not math.isfinite(r["label_us"]) or r["label_us"] < 0:
            raise ValueError("invalid label")
        result.append((lookup[length(r)], r))
    if not any(k == "train" for k, _ in result):
        raise ValueError("empty training set")
    return result
