"""Frozen v1. JSON dicts per task section 4.2. All durations us.
common.io.read(path) JSON/YAML, write(path,obj) atomic JSON, report(out,result,source,start,synthetic=True,metrics=None,warnings=None) writes result.json/report.json start=time.perf_counter().
common.demo.FIX Path contains graph.onnx, graph.json, profile.json (L16), profiles.json list, features.json list, expected.json. common.demo.context(L=16) returns dict. stages = {"A":["n0","n1"],"B":["n2","n3","n4"]}. input_spec={"L":16}.
M1_graph.parser.parse_graph(path,input_spec,stage_config): graph["context"] set by caller, node dtypes=list inputs then outputs, dependencies=list node_ids, source_ids includes name.
M2_profiling.parser.parse_profile(path,context,format_config): profile events shape=[*input_shapes,*output_shapes], correlation_id=node_id, op_events=[{node_id,duration_us}], stage_events=[{stage_id,duration_us}], gap_us,boundary_us,e2e_us.
M3_mapping.rule_builder.build_rules -> records,list rules. rule_applier.apply_rules -> list specs (shapes same convention),list unresolved node_ids.
M4_features.extractor.extract_op_features(graph),extract_kernel_features(events_or_specs,context). granularity lowercase op/kernel/stage/e2e, features numeric dict, object_id=node_id/event_id/spec_id. signature string op_type/kernel_type, category string Matrix etc. label_us.
M5_training.trainer.train_models(features,split_config,model_config) -> store dict, split_config={train:[8,...],calibration:[...],test:[...]}, model_config={"out":str}; save_store(store,path),load_store(path) path DIRECTORY. No unsafe deserialization.
M6_prediction.predictor.predict_graph(graph,rule_store,model_store,context,mode) -> dict nodes,stages,kernels lists PredictionResult; e2e_us,safe_e2e_us,structural_status='valid',validation_status='latency_only' or 'validation_required',calibration_status='calibrated' or 'uncalibrated', domain_status='in_domain' or other. context optional gap_us,boundary_us,e2e_margin (ratio), default_us.
M7_boundary.boundary_search.search_boundary(predict_fn,lengths,slo_us,policy) predict_fn(L)->GraphPrediction
M8_parallel.planner.plan(graph,hardware_candidates,lengths,slo,predictor,boundary_search) hardware_candidates list dict device_id,strategies=['tp','cp'],out directory. predictor(candidate,L)->GraphPrediction. candidate p=1 strategy='serial', rank_graph_paths list strings,communication dict bytes (per rank payload at global L), strategy lowercase. planner must support dynamic lengths via candidate communication metadata.
"""

from typing import Protocol


class Predictor(Protocol):
    def __call__(self, candidate: dict, length: int) -> dict: ...
