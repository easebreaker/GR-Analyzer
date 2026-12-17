from .uncertainty import check


def estimate(v, c, margin):
    return check(v * c.get("local_margin", 0.25) if margin is None else margin)
