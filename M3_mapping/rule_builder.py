import hashlib, json
from operator_registry import registry
from .matcher import signature, match_graph


def build_rules(graph, profile):
    ctx = profile["context"]
    constraints = {
        k: ctx.get(k)
        for k in (
            "device_id",
            "execution_mode",
            "software_version",
            "parallel_degree",
            "strategy",
        )
    }
    records, rules = [], []
    matches = match_graph(
        graph["nodes"],
        profile["kernel_events"],
        context=ctx,
        allow_inference=not (
            not ctx.get("model_id")
            or not ctx.get("graph_id")
            or ctx.get("multi_stream")
            or ctx.get("overlap")
            or ctx.get("mapping_policy") == "linked_only"
        ),
    )
    for n in graph["nodes"]:
        events, status, evidence, reason, candidates = matches[n["node_id"]]
        if (
            None in constraints.values()
            or ctx.get("graph_id") != graph["graph_id"]
            or ctx.get("input_spec") != graph["input_spec"]
        ):
            events, status, evidence, reason, candidates = (
                [],
                "unresolved",
                [],
                "context_mismatch",
                [],
            )
        records.append(
            dict(
                graph_id=graph["graph_id"],
                node_id=n["node_id"],
                event_ids=[e["event_id"] for e in events],
                match_status=status,
                evidence=evidence,
                confidence=None if status == "inferred" else float(bool(events)),
                reason=reason,
                candidate_event_ids=candidates,
                context=ctx,
            )
        )
        if events:
            targets = [
                dict(
                    kernel_type=e["kernel_type"],
                    name_kind=e.get("name_kind")
                    or ("profile" if ctx.get("synthetic") else "kernel"),
                    dtype=e["dtype"],
                    rank=e["rank"],
                    dependencies=[i - 1] if i else [],
                )
                for i, e in enumerate(events)
            ]
            scope = dict(constraints)
            scope["synthetic"] = ctx.get("synthetic", False)
            if status == "inferred":
                scope.update(graph_id=graph["graph_id"], model_id=ctx["model_id"])
            sig = signature(n)
            rid = hashlib.sha256(
                json.dumps(
                    (
                        [sig, targets, scope, n["node_id"]]
                        if status == "inferred"
                        else [sig, targets, scope]
                    ),
                    sort_keys=True,
                ).encode()
            ).hexdigest()[:20]
            rules.append(
                dict(
                    rule_id=rid,
                    registry_version=registry().version,
                    source_signature=sig,
                    target_kernel_specs=targets,
                    shape_rules=["io", "output_pair"][: len(targets)],
                    context_constraints=scope,
                    validated_domain=graph["input_spec"],
                    provenance=dict(
                        run_id=ctx["run_id"], node_id=n["node_id"], evidence=evidence
                    ),
                    status="inferred" if status == "inferred" else "confirmed",
                )
            )
    return records, rules
