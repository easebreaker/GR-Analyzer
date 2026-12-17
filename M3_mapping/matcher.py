def signature(n):
    shapes = n["input_shapes"] + n["output_shapes"]
    return dict(
        op=n["op_type"],
        domain=n["domain"],
        attrs=n["attrs"],
        types=n["dtypes"],
        shapes=[
            (
                ["*"] + s[1:]
                if s and (i != 1 or n["op_type"] != "MatMul") and len(s) >= 2
                else s
            )
            for i, s in enumerate(shapes)
        ],
    )


def match(n, events, nodes):
    ids = n["source_ids"]
    group = [e for e in events if e.get("correlation_id") in ids]
    if not group:
        return [], (
            "ambiguous"
            if any(
                e.get("shape") == n["input_shapes"] + n["output_shapes"] for e in events
            )
            else "unresolved"
        )
    if any(
        sum(e["correlation_id"] in m["source_ids"] for m in nodes) != 1 for e in group
    ):
        return [], "ambiguous"
    if len({(e.get("rank"), e.get("stream")) for e in group}) > 1:
        return [], "ambiguous"
    if all(e.get("start_us") != None for e in group):
        group.sort(key=lambda e: e["start_us"])
    expected = {"MatMul": "MatMulV3", "Add": "Add", "Mul": "Mul", "Sigmoid": "Sigmoid"}
    if (
        n["domain"]
        or n["op_type"] not in expected
        or [e.get("kernel_type") for e in group]
        not in [[expected[n["op_type"]]], [expected[n["op_type"]], "Cast"]]
    ):
        return [], "unresolved"
    if not n["dtypes"][0] or any(e.get("dtype") != n["dtypes"][0] for e in group):
        return [], "unresolved"
    if (
        group[0]["shape"] != n["input_shapes"] + n["output_shapes"]
        or len(group) > 1
        and group[1]["shape"] != n["output_shapes"] * 2
    ):
        return [], "unresolved"
    return group, "matched"
