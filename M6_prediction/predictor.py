from .aggregation import aggregate, combine
from .model_resolver import resolve_and_predict
from .fallback.high_level import prefer_direct


def predict_graph(graph, rule_store, model_store, context, mode):
    from M4_features.extractor import extract_op_features, extract_kernel_features
    from M3_mapping.rule_applier import apply_rules

    if mode not in ("direct", "kernel", "auto"):
        raise ValueError(mode)
    if graph["input_spec"] != context["input_spec"]:
        raise ValueError("shape binding mismatch")
    graph = dict(graph, context=context)
    specs, unresolved = (
        ([], []) if mode == "direct" else apply_rules(graph, rule_store, context)
    )

    def resolve(r):
        return resolve_and_predict(r, r["features"], context, model_store)

    per_node = {}
    for s, r in zip(specs, extract_kernel_features(specs, context)):
        per_node.setdefault(s["owner_node_id"], []).append(
            dict(
                resolve(r),
                owner_node_id=s["owner_node_id"],
                kernel_type=s["kernel_type"],
                mapping_status=s["mapping_status"],
            )
        )
    nodes = []
    kernels = []
    for n, row in zip(graph["nodes"], extract_op_features(graph)):
        key = n["node_id"]
        op = resolve(row)
        children = per_node.get(key)
        kernel = combine(key, "op", children) if children else None
        if prefer_direct(op, kernel, mode):
            result = op
            if mode != "direct":
                result["model_source"] = "direct_" + op["model_source"]
        else:
            result = kernel
            kernels.extend(children)
        nodes.append(dict(result, stage_id=n["stage_id"]))
    inferred = sorted(
        {k["owner_node_id"] for k in kernels if k["mapping_status"] == "inferred"}
    )
    contract = context
    if inferred:
        contract = dict(context, e2e_calibrated=False)
    result = aggregate(nodes, contract)
    if inferred:
        result.update(
            calibration_status="uncalibrated", validation_status="validation_required"
        )
        result["warnings"].append(
            "inferred mapping requires validation: " + ", ".join(inferred)
        )
    if graph.get("unresolved_shapes"):
        result.update(
            calibration_status="uncalibrated", validation_status="validation_required"
        )
        result["warnings"].append("unresolved tensor shapes")
    return dict(
        result,
        inferred_nodes=inferred,
        kernels=kernels,
        unresolved_nodes=unresolved,
        mode=mode,
    )
