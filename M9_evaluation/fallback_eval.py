from .latency_eval import latency


def fallback(pairs):
    subset = [
        pair
        for pair in pairs
        if pair[0].get("fallback_level") not in (None, "L1", 1, "exact")
    ]
    return dict(
        fallback_rate=len(subset) / len(pairs),
        fallback=latency(subset) if subset else None,
    )
