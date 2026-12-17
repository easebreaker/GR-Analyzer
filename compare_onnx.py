"""Paired ONNX assessment, with isolated training stores and a shared split."""

import time
from argparse import Namespace
from pathlib import Path
from uuid import uuid4
from common.io import write, report
from M1_graph.sources import load_graph
from M3_mapping.rule_applier import apply_rules
from M4_features.extractor import extract_op_features
from pipeline import args, load, infer
from train import run as train

MODES = ("static", "dynamic")


def compare_shapes(static, dynamic):
    """Compare matching node outputs, never align different graphs by position."""

    def outputs(g):
        return {
            n["node_id"]: (
                n["domain"],
                n["op_type"],
                n["dependencies"],
                n["attrs"],
                n["input_shapes"],
                n["output_shapes"],
                n["dtypes"],
            )
            for n in g["nodes"]
        }

    a, b = outputs(static), outputs(dynamic)
    differences = []
    for key in sorted(a.keys() | b.keys()):
        left, right = a.get(key), b.get(key)
        if left == right:
            continue
        kind = (
            "structure"
            if not left or not right or left[:4] != right[:4]
            else "shape_or_dtype"
        )
        differences.append(dict(node_id=key, kind=kind, static=left, dynamic=right))
    return differences


def inspect_graph(c, L, k):
    start = time.perf_counter()
    graph = load_graph(c, dict(c["context"]["input_spec"], L=L))
    elapsed = (time.perf_counter() - start) * 1000
    stats = graph["shape_stats"]
    features = extract_op_features(dict(graph, context=c["context"]))
    row = dict(
        L=L,
        mode=c["graph_mode"],
        path=graph["graph_path"],
        parse_ms=elapsed,
        intermediate_count=stats["total"],
        exported_complete=stats["exported_complete"],
        recovered=stats["recovered"],
        still_missing=stats["missing"],
        complete_ratio=stats["complete_ratio"],
        incomplete_ops=[
            r["object_id"] for r in features if "shape" in r["missing_features"]
        ],
    )
    if k is not None:
        r = infer(graph, c, k, "kernel")
        specs, missing = apply_rules(graph, k[0], r["context"])
        row.update(
            kernel_specs=len(specs),
            unmapped=missing,
            mapping_coverage=(
                1 - len(missing) / len(graph["nodes"]) if graph["nodes"] else None
            ),
            **{
                key: r[key]
                for key in (
                    "e2e_us",
                    "safe_e2e_us",
                    "fallback_counts",
                    "inferred_nodes",
                    "validation_status",
                )
            },
        )
    return graph, row


def run(a, base):
    start = time.perf_counter()
    runs = {}
    metrics = {}
    rows = []
    diffs = {}
    warnings = []
    for mode in MODES:
        c = dict(base, graph_mode=mode, run_id=uuid4().hex)
        k = None
        if not a.shapes_only:
            target = a.out / mode
            result = train(Namespace(out=target, profiles=a.profiles), c)
            k = load(target / "knowledge", c)
            metrics[mode] = {
                v: e["metrics"].get("e2e") for v, e in result["experiments"].items()
            }
        runs[mode] = (c, k)
    lengths = sorted(set(base["lengths"]) | set(base.get("split", {}).get("test", [])))
    if not lengths:
        raise ValueError("empty comparison grid")
    for L in lengths:
        graphs = {}
        for mode in MODES:
            c, k = runs[mode]
            try:
                g, row = inspect_graph(c, L, k)
            except FileNotFoundError as exc:
                warnings.append(str(exc))
                rows.append(dict(mode=mode, L=L, error=str(exc)))
                continue
            graphs[mode] = g
            rows.append(row)
            if row["still_missing"]:
                warnings.append(f"{mode} L={L}: unresolved intermediates")
        if len(graphs) == 2:
            differences = compare_shapes(graphs["static"], graphs["dynamic"])
            diffs[str(L)] = differences
            if differences:
                warnings.append(f"L={L}: {len(differences)} differing nodes")
    summary = {}
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode and "error" not in r]
        paths = {r["path"] for r in subset}
        summary[mode] = dict(
            lengths=len(subset),
            files=len(paths),
            onnx_bytes=sum(Path(p).stat().st_size for p in paths),
            exported_complete=sum(r["exported_complete"] for r in subset),
            recovered=sum(r["recovered"] for r in subset),
            missing=sum(len(r["still_missing"]) for r in subset),
            parse_ms=sum(r["parse_ms"] for r in subset),
        )
    result = dict(
        run_id=base["run_id"],
        summary=summary,
        held_out=metrics,
        rows=rows,
        differences=diffs,
        paired_lengths=len(diffs),
        requested_lengths=lengths,
    )
    write(a.out / "comparison.csv", rows)
    report(
        a.out,
        result,
        a.config or "configs/demo.yaml",
        start,
        base["synthetic"],
        dict(summary=summary, held_out=metrics),
        warnings,
    )
    lines = [
        "# ONNX 双路径对照 · " + ("合成" if base["synthetic"] else "真实"),
        f"\n同长度可比较 {len(diffs)}/{len(lengths)}，存在节点差异的长度数 {sum(bool(v) for v in diffs.values())}。\n",
        "|路径|文件数|文件字节|导出完整|推断补齐|仍缺失|解析合计 ms|留出 Kernel 路径 E2E MAE (μs)|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, s in summary.items():
        mae = (metrics.get(mode, {}).get("kernel") or {}).get("mae_us")
        lines.append(
            f"|{mode}|{s['files']}|{s['onnx_bytes']}|{s['exported_complete']}|{s['recovered']}|{s['missing']}|{s['parse_ms']:.3f}|{mae if mae is not None else 'N/A'}|"
        )
    if metrics:
        lines.extend(
            [
                "",
                "## 留出数据",
                "",
                "|路径|模式|样本数|MAE (μs)|MAPE|容差覆盖|",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for mode, variants in metrics.items():
            for variant, m in variants.items():
                if m:
                    lines.append(
                        f"|{mode}|{variant}|{m['n']}|{m['mae_us']:.6g}|{m['mape']}|{m.get('tolerance_coverage')}|"
                    )
    if any(r.get("still_missing") for r in rows):
        lines.extend(
            [
                "",
                "## 未补齐的中间张量",
                "",
                "|路径|L|张量|形状不完整的算子|",
                "|---|---:|---|---|",
            ]
        )
        for row in rows:
            if row.get("still_missing"):
                lines.append(
                    f"|{row['mode']}|{row['L']}|{', '.join(row['still_missing'])}|{', '.join(row['incomplete_ops'])}|"
                )
    lines += [
        "",
        "按长度累计中间张量，文件体积不含外部权重。解析计时仅用于本次诊断。逐长度数据见 comparison.csv，节点差异见 result.json。",
        "",
    ] + warnings
    write(a.out / "report.md", "\n".join(lines))
    print("\n".join(lines[:7]))


if __name__ == "__main__":
    run(*args("compare"))
