from .matcher import signature
from operator_registry import registry


def apply_rules(graph, rule_store, context):
    specs, unknown = [], []
    last = {}
    for n in graph["nodes"]:
        key = n["node_id"]
        if any(
            s is None or any(type(d) != int for d in s)
            for s in n["input_shapes"] + n["output_shapes"]
        ):
            unknown.append(key)
            continue
        sig = signature(n)
        choices = {
            r["rule_id"]: r
            for r in rule_store
            if (
                r["status"] == "confirmed"
                or (
                    r["status"] == "inferred"
                    and context.get("mapping_policy") != "linked_only"
                    and not context.get("multi_stream")
                    and not context.get("overlap")
                    and r["provenance"]["node_id"] == key
                    and graph["graph_id"] == r["context_constraints"]["graph_id"]
                )
            )
            and r.get("registry_version") == registry().version
            and r["source_signature"] == sig
            and all(
                context.get(k, False if k == "synthetic" else None) == v
                for k, v in r["context_constraints"].items()
            )
        }
        linked = {k: r for k, r in choices.items() if r["status"] == "confirmed"}
        if linked:
            choices = linked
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
                    mapping_status=r["status"],
                )
            )
            deps = [sid]
            last[key] = sid
    return specs, unknown
