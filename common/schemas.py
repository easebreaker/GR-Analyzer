"""Required fields of JSON artifacts. Unknown measurements use null and reason."""

from .errors import ContractError

VERSION = "0.1"
fields = {
    "GraphInfo": "graph_id nodes input_spec graph_path unresolved_shapes",
    "ProfileRun": "context kernel_events",
    "MappingRecord": "graph_id node_id event_ids match_status evidence confidence context",
    "MappingRule": "rule_id source_signature target_kernel_specs shape_rules context_constraints validated_domain provenance status",
    "KernelSpec": "owner_node_id spec_id kernel_type shapes dtype dependencies rank rule_id status",
    "FeatureRecord": "object_id granularity signature category features feature_units context missing_features",
    "ModelManifest": "model_id granularity feature_order model_type artifact_path domain context metrics split_id version",
    "PredictionResult": "object_id granularity latency_us tolerance_us safe_latency_us model_source fallback_level domain_status calibration_status assumptions warnings",
    "GraphPrediction": "nodes stages kernels e2e_us safe_e2e_us coverage fallback_counts structural_status validation_status",
    "StrategyCandidate": "device_id p strategy rank_graph_paths layout communication structural_status deployability_status",
    "BoundaryResult": "candidate_id valid_intervals continuous_prefix_max nominal_max safe_max reason feasibility_status",
    "Context": "run_id model_id graph_id device_id execution_mode software_version parallel_degree strategy input_spec",
}


def validate(kind, row):
    missing = set(fields[kind].split()) - row.keys()
    if missing:
        raise ContractError(f"{kind} missing {sorted(missing)}")
    if row.get("schema_version", VERSION) != VERSION:
        raise ContractError("incompatible version")
    return row


# Machine-readable minimum contract for artifact consumers.
schemas = {
    name: {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": name,
        "type": "object",
        "required": keys.split(),
        "properties": {"schema_version": {"const": VERSION}},
    }
    for name, keys in fields.items()
}
