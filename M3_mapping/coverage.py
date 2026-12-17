def coverage(records, profile):
    ids = {i for r in records for i in r["event_ids"]}
    events = profile["kernel_events"]
    total = sum(e.get("duration_us") or 0 for e in events)
    linked = {
        i for r in records if r["match_status"] == "matched" for i in r["event_ids"]
    }
    return dict(
        confirmed_nodes=sum(r["match_status"] == "matched" for r in records),
        inferred_nodes=sum(r["match_status"] == "inferred" for r in records),
        unresolved_nodes=sum(r["match_status"] == "unresolved" for r in records),
        ambiguous_nodes=sum(r["match_status"] == "ambiguous" for r in records),
        confirmed_time_coverage=(
            sum(e.get("duration_us") or 0 for e in events if e["event_id"] in linked)
            / total
            if total
            else None
        ),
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
