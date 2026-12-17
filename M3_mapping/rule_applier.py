from .matcher import signature


def apply_rules(graph, rule_store, context):
    specs, unknown = [], []
    last = {}
    for n in graph["nodes"]:
        key = n["node_id"]
        choices = {
            r["rule_id"]: r
            for r in rule_store
            if r["status"] == "confirmed"
            and r["source_signature"] == signature(n)
            and all(context.get(k) == v for k, v in r["context_constraints"].items())
        }
        if len(choices) != 1:
            unknown.append(key)
            continue
        r = next(iter(choices.values()))
        shapes = {
            "io": n["input_shapes"] + n["output_shapes"],
            "output_pair": n["output_shapes"] * 2,
        }
        if r["shape_rules"] not in [["io"], ["io", "output_pair"]] or len(
            r["shape_rules"]
        ) != len(r["target_kernel_specs"]):
            unknown.append(key)
            continue
        deps = [last[k] for k in n["dependencies"] if k in last]
        for i, target in enumerate(r["target_kernel_specs"]):
            sid = f"{key}:k{i}"
            specs.append(
                dict(
                    target,
                    owner_node_id=key,
                    spec_id=sid,
                    shapes=shapes[r["shape_rules"][i]],
                    dependencies=deps,
                    rule_id=r["rule_id"],
                    status="applied",
                )
            )
            deps = [sid]
            last[key] = sid
    return specs, unknown
