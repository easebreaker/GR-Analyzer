from M5_training.empirical import predict


def upperlimit(models, f, context):
    if not models:
        return None
    ref = max(models, key=lambda m: predict(m, f))
    return ref, predict(ref, f) * context.get("upper_factor", 1.5)
