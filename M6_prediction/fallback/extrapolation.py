def in_domain(model, f, c):
    a, b = model["length_range"]
    return a <= c["input_spec"]["L"] <= b and all(
        lo <= f[k] <= hi for k, (lo, hi) in model["domain"].items()
    )
