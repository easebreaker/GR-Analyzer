def rank_bottlenecks(graph_prediction):
    """Compare with prior length if supplied, project over one equal step."""
    prior = {
        r["object_id"]: r["latency_us"]
        for r in graph_prediction.get("previous_stages", [])
    }
    ranked = []
    for stage in graph_prediction["stages"]:
        name, cost = stage["object_id"], stage["latency_us"]
        change = cost - prior[name] if name in prior else None
        ranked.append(
            dict(
                object_id=name,
                latency_us=cost,
                growth_us=change,
                growth_ratio=change / prior[name] if prior.get(name) else None,
                score_us=cost + max(0, change or 0),
            )
        )
    return sorted(ranked, key=lambda x: -x["score_us"])
