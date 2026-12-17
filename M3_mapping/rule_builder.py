import hashlib, json
from .matcher import signature, match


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
    for n in graph["nodes"]:
        events, status = match(n, profile["kernel_events"], graph["nodes"])
        if (
            None in constraints.values()
            or ctx.get("graph_id") != graph["graph_id"]
            or ctx.get("input_spec") != graph["input_spec"]
        ):
            events, status = [], "unresolved"
        evidence = (
            ["correlation_id", "semantics", "shape", "profile_order"] if events else []
        )
        records.append(
            dict(
                graph_id=graph["graph_id"],
                node_id=n["node_id"],
                event_ids=[e["event_id"] for e in events],
                match_status=status,
                evidence=evidence,
                confidence=float(bool(events)),
                context=ctx,
            )
        )
        if events:
            targets = [
                dict(
                    kernel_type=e["kernel_type"],
                    dtype=e["dtype"],
                    rank=e["rank"],
                    dependencies=[i - 1] if i else [],
                )
                for i, e in enumerate(events)
            ]
            sig = signature(n)
            rid = hashlib.sha256(
                json.dumps([sig, targets, constraints], sort_keys=True).encode()
            ).hexdigest()[:20]
            rules.append(
                dict(
                    rule_id=rid,
                    source_signature=sig,
                    target_kernel_specs=targets,
                    shape_rules=["io", "output_pair"][: len(targets)],
                    context_constraints=constraints,
                    validated_domain=graph["input_spec"],
                    provenance=dict(run_id=ctx["run_id"], node_id=n["node_id"]),
                    status="confirmed",
                )
            )
    return records, rules
