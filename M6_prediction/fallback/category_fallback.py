from M5_training.empirical import predict


def shared(m, f, store, c):
    return predict(m, f) * (
        store["fallback"].get(m["model_id"]) or c.get("category_factor", 1.25)
    )
