import onnx
from .shape_inference import infer
from .stage_partition import partition


def parse_graph(onnx_path, input_spec, stage_config):
    model = onnx.load(str(onnx_path), load_external_data=False)
    g, tensors = infer(model, input_spec)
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
    return dict(
        graph_id=g.name,
        graph_path=str(onnx_path),
        input_spec=input_spec,
        nodes=nodes,
        tensors=tensors,
        unresolved_shapes=unknown,
    )
