def mapping(rows):
    matched = [r for r in rows if r.get("event_ids")]
    known = [r for r in matched if r.get("truth") is not None]
    return dict(
        coverage=len(matched) / len(rows) if rows else None,
        accuracy=(
            sum(r["truth"] == r["event_ids"] for r in known) / len(known)
            if known
            else None
        ),
    )
