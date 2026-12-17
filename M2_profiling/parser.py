import csv
from common.io import read
from operator_registry import lookup
from .normalizer import normalize, duration


def parse_profile(path, context, format_config):
    if str(path).lower().endswith(".csv"):
        with open(path, encoding="utf-8-sig") as f:
            data = list(csv.DictReader(f))
    else:
        data = read(path)
    p = dict(kernel_events=data) if isinstance(data, list) else dict(data)
    scale = {"us": 1, "ns": 0.001, "ms": 1000, "s": 1000000}[
        format_config.get("unit", "us")
    ]
    p["context"] = {**p.get("context", {}), **context}
    for k in ("gap_us", "boundary_us", "e2e_us"):
        p[k] = duration(p.get(k), scale)
    for k in ("op_events", "stage_events"):
        for r in p.get(k, []) or []:
            r["duration_us"] = duration(r.get("duration_us"), scale)
    seen = {}
    events = []
    aggregates = []
    warnings = []
    ids = set()
    for i, row in enumerate(p.get("kernel_events", [])):
        row = {
            **row,
            **{
                k: row[v]
                for k, v in format_config.get("aliases", {}).items()
                if v in row
            },
        }
        if "count" in row and "total_time" in row:
            aggregates.append(dict(row, total_us=duration(row["total_time"], scale)))
            continue
        e = normalize(row, scale)
        key = (e["rank"], e["event_id"])
        if key[1] != None and key in seen:
            if seen[key] != e:
                raise ValueError("conflicting duplicate event")
            warnings.append(f"duplicate event {key}")
            continue
        seen[key] = e.copy()
        eid = str(key[1]) if key[1] != None else f"row-{i}"
        if eid in ids:
            eid = f"{key[0]}:{eid}"
        if eid in ids:
            raise ValueError("ambiguous event id")
        ids.add(eid)
        missing = [k for k, v in e.items() if v is None]
        if missing:
            warnings.append(f"{eid}: missing {missing}")
        if e.get("timing_inconsistent"):
            warnings.append(f"{eid}: inconsistent timing")
        e["event_id"] = eid
        e["name_kind"] = (
            e.get("name_kind")
            or format_config.get("name_kind")
            or ("profile" if p["context"].get("synthetic") else "kernel")
        )
        match = lookup(e["kernel_type"], e["name_kind"], p["context"])
        e["operator"] = {
            k: match[k]
            for k in (
                "name_kind",
                "standard_name",
                "match",
                "category",
                "classification_status",
                "candidate_categories",
            )
        }
        events.append(e)
    return dict(
        p,
        kernel_events=events,
        aggregates=aggregates,
        instance_mapping_unavailable=not events,
        warnings=warnings,
    )
