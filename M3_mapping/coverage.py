def coverage(records, profile):
    ids = {i for r in records for i in r["event_ids"]}
    events = profile["kernel_events"]
    total = sum(e.get("duration_us") or 0 for e in events)
    return dict(
        node_coverage=(
            sum(bool(r["event_ids"]) for r in records) / len(records)
            if records
            else None
        ),
        time_coverage=(
            sum(e["duration_us"] or 0 for e in events if e["event_id"] in ids) / total
            if total
            else None
        ),
    )
