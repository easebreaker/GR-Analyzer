from math import prod
from . import matrix, elementwise, communication, indexing
from .data_movement import sizes

from operator_registry import registry


def extract(key, kind, op, shapes, dtypes, ctx, item):
    namespace = (
        "onnx"
        if kind == "op"
        else item.get("name_kind") or ("profile" if ctx.get("synthetic") else "kernel")
    )
    reg = registry()
    info = reg.lookup(op, namespace, ctx)
    category = info["category"]
    extractor = info["extractor"]
    f = {}
    missing = []
    if not shapes or any(s is None or any(type(x) != int for x in s) for s in shapes):
        missing.append("shape")
    else:
        if any(x < 0 for s in shapes for x in s):
            raise ValueError("negative shape")
        f["numel"] = prod(shapes[-1])
        if extractor == "data_movement" and info["standard_name"] in (
            "Reshape",
            "View",
        ):
            f["logical_bytes"] = 0
        elif len(dtypes) == len(shapes) and all(t in sizes for t in dtypes):
            f["logical_bytes"] = sum(prod(s) * sizes[t] for s, t in zip(shapes, dtypes))
        else:
            missing.append("logical_bytes")
        if extractor == "matrix":
            if len(shapes) == 3:
                f["flops"] = matrix.flops(*shapes)
            else:
                missing.append("flops")
        elif extractor == "elementwise" and len(shapes) > 1:
            f["flops"] = elementwise.flops(shapes)
        elif extractor == "indexing" and len(shapes) >= 2:
            f["index_count"] = indexing.indices(shapes)
        elif extractor == "communication":
            communication.message(
                f,
                item.get("group_size", ctx.get("parallel_degree")),
                sizes.get(dtypes[-1]) if dtypes else None,
            )
            missing.extend(k for k in ("group_size", "message_bytes") if k not in f)
        elif extractor is None:
            missing.append("workload")
    if item.get("hbm_bytes") is not None:
        f["hbm_bytes"] = item["hbm_bytes"]
    return dict(
        object_id=key,
        granularity=kind,
        signature=info["standard_name"] or op,
        raw_name=op,
        name_kind=info["name_kind"],
        registry_version=reg.version,
        classification_status=info["classification_status"],
        extractor=extractor,
        category=category,
        features=f,
        feature_units={k: "bytes" if k.endswith("bytes") else "count" for k in f},
        context=ctx,
        label_us=item.get("duration_us"),
        missing_features=missing,
    )


def extract_op_features(graph):
    return [
        extract(
            n["node_id"],
            "op",
            (n["domain"] + "::" if n.get("domain") else "") + n["op_type"],
            n["input_shapes"] + n["output_shapes"],
            n["dtypes"],
            graph.get("context", dict(input_spec=graph["input_spec"])),
            n,
        )
        for n in graph["nodes"]
    ]


def extract_kernel_features(events_or_specs, context):
    result = []
    for e in events_or_specs:
        shapes = e.get("shape") or e.get("shapes") or []
        result.append(
            extract(
                e.get("event_id") or e["spec_id"],
                "kernel",
                e["kernel_type"],
                shapes,
                e.get("dtypes") or [e.get("dtype")] * len(shapes),
                context,
                e,
            )
        )
    return result
