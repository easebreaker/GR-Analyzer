def prefer_direct(op, kernel, mode):
    if not kernel:
        return True
    if kernel["fallback_level"] > op["fallback_level"]:
        return True
    if mode == "auto" and kernel["fallback_level"] == op["fallback_level"]:
        return op["cv_mae_us"] is not None and (
            kernel["cv_mae_us"] is None or op["cv_mae_us"] + 1e-9 < kernel["cv_mae_us"]
        )
    return False
