def planning(c):
    out = {}
    if "boundary" in c:
        a, b = c["boundary"]
        if a is not None and b is not None:
            out["boundary_absolute_error"] = abs(a - b)
    if c.get("devices"):
        out["excess_devices"] = sum(max(0, p - t) for p, t in c["devices"])
    return out
