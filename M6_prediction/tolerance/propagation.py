from .uncertainty import check


def propagate(total, local, c):
    ratio = c.get("e2e_margin")
    return check(
        total
        + (
            check(ratio) * total
            if ratio is not None
            else local + check(c.get("uncovered_us", 0))
        )
    )
