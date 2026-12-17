import onnx
from .shape_inference import infer, bindings, intermediate_shapes
from .stage_partition import partition


def parse_graph(onnx_path, input_spec, stage_config, *, mode="auto", length_axis=None):
    model = onnx.load(str(onnx_path), load_external_data=False)
    names_before, complete = intermediate_shapes(model)
    bound = bindings(model, input_spec, mode, length_axis)
    g, tensors = infer(model, bound)
    stages = partition(stage_config)
    names = {n.name for n in g.node if n.name}
    used = set()
    owner = {}
    nodes = []
    for i, n in enumerate(g.node):
        key = n.name
        if not key or key in used:
            key = f"node_{i}"
            while key in names or key in used:
                key += "_"
        used.add(key)
        for x in [*n.input, *n.output]:
            if x:
                tensors.setdefault(x, dict(shape=None, dtype=None))

        def shapes(xs):
            return [tensors.get(x, {}).get("shape") for x in xs]

        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        import json

        attrs = json.loads(
            json.dumps(
                attrs,
                default=lambda x: (
                    x.decode(errors="replace") if isinstance(x, bytes) else str(type(x))
                ),
            )
        )
        src = [key] + [
            p.value
            for p in n.metadata_props
            if p.key in ("source_id", "correlation_id")
        ]
        nodes.append(
            dict(
                node_id=key,
                op_type=n.op_type,
                domain=n.domain,
                attrs=attrs,
                inputs=list(n.input),
                outputs=list(n.output),
                input_shapes=shapes(n.input),
                output_shapes=shapes(n.output),
                dtypes=[tensors.get(x, {}).get("dtype") for x in [*n.input, *n.output]],
                stage_id=stages.get(key),
                source_ids=src,
                dependencies=list(
                    dict.fromkeys(owner[x] for x in n.input if x in owner)
                ),
            )
        )
        owner.update({x: key for x in n.output if x})
    unknown = [
        k
        for k, t in tensors.items()
        if t["shape"] is None or any(type(x) != int for x in t["shape"])
    ]
    missing = sorted(names_before.intersection(unknown))
    stats = dict(
        total=len(names_before),
        exported_complete=len(complete),
        recovered=len(names_before - complete - set(missing)),
        missing=missing,
        complete_ratio=1 - len(missing) / len(names_before) if names_before else None,
    )
    return dict(
        graph_mode=mode,
        shape_stats=stats,
        graph_id=g.name,
        graph_path=str(onnx_path),
        input_spec=input_spec,
        nodes=nodes,
        tensors=tensors,
        unresolved_shapes=unknown,
    )
