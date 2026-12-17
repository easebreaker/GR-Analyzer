from statistics import mean


def latency(pairs):
    errors = [p["latency_us"] - t["latency_us"] for p, t in pairs]
    relative = [
        abs(e) / t["latency_us"] for e, (_, t) in zip(errors, pairs) if t["latency_us"]
    ]
    return dict(
        n=len(errors),
        mae_us=mean(map(abs, errors)),
        mape=mean(relative) if relative else None,
        mape_n=len(relative),
        underestimate_rate=mean(e < -1e-9 for e in errors),
    )
