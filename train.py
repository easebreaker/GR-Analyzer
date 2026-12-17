import glob, time
import numpy as np
from common.io import report, read, write
from common.schemas import validate, VERSION
from pipeline import args, digest, load_graph
from M2_profiling.parser import parse_profile
from M3_mapping.rule_builder import build_rules
from M4_features.extractor import extract_op_features, extract_kernel_features
from M5_training.trainer import train_models
from M5_training.dataset import environment
from M6_prediction.predictor import predict_graph
from M9_evaluation.report import save, evaluate


def samples(g, p):
    ctx = p["context"]
    yield from extract_kernel_features(p["kernel_events"], ctx)
    labels = {e["node_id"]: e["duration_us"] for e in p.get("op_events") or []}
    for r in extract_op_features(g):
        if r["object_id"] in labels:
            yield dict(r, label_us=labels[r["object_id"]])
    for e in p.get("stage_events") or []:
        s = e["stage_id"]
        yield dict(
            object_id=s,
            granularity="stage",
            signature=s,
            category="Stage",
            features={"L": ctx["input_spec"]["L"]},
            feature_units={"L": "count"},
            context=ctx,
            label_us=e["duration_us"],
            missing_features=[],
        )


def run(a, c):
    start = time.perf_counter()
    graph_hashes = {}
    seen_paths = {}
    files = a.profiles or c["profiles"]
    if isinstance(files, str):
        files = sorted(glob.glob(files))
    root = a.out / "knowledge"
    split = c["split"]
    groups = {name: [] for name in split}
    rules = {}
    rows = []
    warnings = []
    ids = set()
    for entry in files:
        if isinstance(entry, str):
            entry = {"path": entry}
        p = parse_profile(entry["path"], entry.get("context", {}), c.get("format", {}))
        warnings.extend(p["warnings"])
        ctx = validate("Context", p["context"])
        if ctx.setdefault("synthetic", c["synthetic"]) != c["synthetic"]:
            raise ValueError("mixed data sources")
        if ctx["run_id"] in ids:
            raise ValueError("duplicate run")
        ids.add(ctx["run_id"])
        (name,) = [key for key, v in split.items() if ctx["input_spec"]["L"] in v]
        g = load_graph(c, ctx["input_spec"])
        path = g["graph_path"]
        if path not in seen_paths:
            seen_paths[path] = digest(path)
        graph_hashes[str(ctx["input_spec"]["L"])] = seen_paths[path]
        if g["unresolved_shapes"]:
            warnings.append(f"{path}: {len(g['unresolved_shapes'])} unresolved shapes")
        g.update(context=ctx)
        if not c["synthetic"] and not ctx.get("dtype"):
            raise ValueError("provide dtype in real profiling context")
        if len({(e.get("rank"), e.get("stream")) for e in p["kernel_events"]}) > 1:
            warnings.append(
                f"{ctx['run_id']}: nonserial profile excluded from E2E calibration"
            )
            ctx["multi_stream"] = True
        if ctx["graph_id"] != g["graph_id"]:
            raise ValueError("graph mismatch")
        groups[name].append((g, p))
        rows.extend(samples(g, p))
        if name == "train":
            for flag in ("multi_stream", "overlap"):
                if c["context"].get(flag):
                    ctx[flag] = True
            if c["context"].get("mapping_policy") == "linked_only":
                ctx["mapping_policy"] = "linked_only"
            records, built = build_rules(g, p)
            write(
                a.out / "mapping" / f"sample-{len(groups[name]):04d}.json",
                dict(run_id=ctx["run_id"], schema_version=VERSION, records=records),
            )
            for rule in built:
                stored = rules.setdefault(
                    rule["rule_id"],
                    dict(rule, validated_domain={"input_specs": []}, training_runs=[]),
                )
                stored["validated_domain"]["input_specs"].append(g["input_spec"])
                stored["training_runs"].append(ctx["run_id"])
    rules = list(rules.values())
    store = train_models(
        rows, split, dict(out=root / "performance_models", run_id=c["run_id"])
    )
    if store["skipped_signatures"]:
        warnings.append(dict(unclassified_or_reserved=store["skipped_signatures"]))
    if not store["models"]:
        warnings.append("No trainable models. Inspect registry evidence and shapes.")
    write(a.out / "curves.csv", store["curves"])
    execution = {
        **environment(dict(c["context"], synthetic=c["synthetic"])),
        **{
            k: c["context"].get(k, 0)
            for k in ("gap_us", "boundary_us", "communication_us", "sync_us")
        },
    }

    def predict(g, p, mode, margin=None, bare=False):
        ctx = {**c.get("fallback", {}), **c["context"], **p["context"]}
        if bare:
            ctx.update(gap_us=0, boundary_us=0)
        if margin is not None:
            ctx.update(e2e_margin=margin, e2e_calibrated=True)
        return predict_graph(g, rules, store, ctx, mode)

    margins = {}
    experiments = {}
    mappings = []
    for mode in ("kernel", "direct", "auto"):
        errors = []
        calibrated_lengths = set()
        for g, p in groups["calibration"]:
            if (
                g["unresolved_shapes"]
                or p["context"].get("multi_stream")
                or p["e2e_us"] is None
                or environment(p["context"]) != environment(execution)
            ):
                continue
            r = predict(g, p, mode)
            if (
                r["domain_status"] != "in_domain"
                or r["coverage"] < 1
                or r["unresolved_nodes"]
                or r["inferred_nodes"]
            ):
                continue
            calibrated_lengths.add(g["input_spec"]["L"])
            errors.append(max(0, p["e2e_us"] / max(1e-9, r["e2e_us"]) - 1))
        margins[mode] = (
            float(np.quantile(errors, 0.95, method="higher"))
            if len(calibrated_lengths) >= 2
            else None
        )
    for variant in ("kernel", "direct", "auto", "kernel_without_overhead"):
        bare = variant == "kernel_without_overhead"
        mode = "kernel" if bare else variant
        pred, truth = [], []
        for g, p in groups["test"]:
            r = predict(g, p, mode, None if bare else margins[mode], bare)

            def pair(level, key, y, t):
                if t is None:
                    return
                base = dict(object_id=key, granularity=level, context=p["context"])
                pred.append({**base, **y})
                truth.append(dict(base, latency_us=t))

            pair(
                "e2e",
                "graph",
                dict(latency_us=r["e2e_us"], safe_latency_us=r["safe_e2e_us"]),
                p["e2e_us"],
            )
            for level, idkey in [("op", "node"), ("stage", "stage")]:
                labels = {
                    e[idkey + "_id"]: e["duration_us"]
                    for e in p.get(level + "_events") or []
                }
                for y in r[idkey + "s"]:
                    pair(level, y["object_id"], y, labels.get(y["object_id"]))
            if mode == "kernel" and c["synthetic"]:
                node_ids = {n["node_id"] for n in g["nodes"]}
                complete = bool(p["kernel_events"]) and all(
                    e.get("correlation_id") in node_ids for e in p["kernel_events"]
                )
                for n in g["nodes"]:
                    key = n["node_id"]
                    observed = [
                        e
                        for e in p["kernel_events"]
                        if complete and e["correlation_id"] == key
                    ]
                    predicted = [e for e in r["kernels"] if e["owner_node_id"] == key]
                    if not bare:
                        mappings.append(
                            dict(
                                event_ids=[e["kernel_type"] for e in predicted],
                                truth=(
                                    [e["kernel_type"] for e in observed]
                                    if complete
                                    else None
                                ),
                            )
                        )
                    for y, t in zip(predicted, observed):
                        if y["kernel_type"] == t["kernel_type"]:
                            pair("kernel", y["object_id"], y, t["duration_us"])
        experiments[variant] = evaluate(
            pred,
            truth,
            dict(
                run_id=c["run_id"],
                slo_us=c.get("slo_us"),
                mapping=mappings if mode == "kernel" else [],
            ),
        )
    meta = dict(schema_version=VERSION, run_id=c["run_id"], synthetic=c["synthetic"])
    for name, data in dict(
        rules=dict(rules=rules),
        hardware=dict(devices=c["hardware"]),
        fallback=dict(coefficients=store["fallback"], config=c.get("fallback")),
        tolerance=dict(paths=margins, local=store["tolerance"]),
    ).items():
        write(root / (name + ".json"), dict(**meta, **data))
    hashes = {
        str(p.relative_to(root)): digest(p)
        for p in root.rglob("*.json")
        if p.name != "manifest.json"
    }
    write(
        root / "manifest.json",
        dict(
            **meta,
            hashes=hashes,
            execution=execution,
            split=split,
            registry_version=store["registry_version"],
            graph_mode=c["graph_mode"],
            graph_hashes=graph_hashes,
            graph_hash=(
                next(iter(seen_paths.values()))
                if c["graph_mode"] == "dynamic"
                else None
            ),
        ),
    )
    result = dict(
        **meta,
        graph_mode=c["graph_mode"],
        models=len(store["models"]),
        rules=len(rules),
        split=split,
        experiments=experiments,
        margins=margins,
    )
    save(a.out, result, files, start, c["synthetic"])
    report(a.out, result, files, start, c["synthetic"], result, warnings)
    return result


if __name__ == "__main__":
    run(*args("train"))
