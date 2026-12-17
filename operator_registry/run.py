"""Name and classification coverage; latency weighting only uses supplied durations."""

import argparse
import math
import time
from pathlib import Path
from common.io import read, write, report
from . import registry
from .registry import ROOT


def coverage(rows):
    total = len(rows)
    timed = [r for r in rows if r["duration_us"] is not None]
    duration = math.fsum(r["duration_us"] for r in timed)

    def rates(predicate):
        count = sum(predicate(r) for r in rows)
        measured = math.fsum(r["duration_us"] for r in timed if predicate(r))
        return dict(
            count=count,
            instances=count / total if total else None,
            duration_us=measured if timed else None,
            time_weighted=measured / duration if duration else None,
        )

    return dict(
        instances=total,
        timed_instances=len(timed),
        total_duration_us=duration if timed else None,
        name_coverage=rates(lambda r: r["standard_name"] is not None),
        category_coverage=rates(lambda r: r["classification_status"] == "reviewed"),
        extractor_coverage=rates(lambda r: bool(r["extractor"])),
        unknown_ratio=rates(lambda r: r["standard_name"] is None),
    )


def model_type(info, store, ctx):
    """Inventory only: no inference without measured shape inputs."""
    if not store or not info["extractor"]:
        return None, None
    from M5_training.dataset import environment

    for level, sig in [("individual", info["standard_name"]), ("category", None)]:
        for m in store["models"]:
            if (
                m["granularity"] == "kernel"
                and m["context"] == environment(ctx)
                and m["category"] == info["category"]
                and m["signature"] == sig
                and (sig is None or m["name_kind"] == info["name_kind"])
            ):
                return m["model_type"], level
    return None, None


def analyze(data, store=None):
    if isinstance(data, list):
        data = {"events": data}
    ctx = dict(data.get("context", {}))
    ctx.setdefault("synthetic", data.get("synthetic", False))
    samples = data.get("events", data.get("kernel_events"))
    if not isinstance(samples, list):
        raise ValueError("expected events or kernel_events")
    rows = []
    for i, event in enumerate(samples):
        e = {"name": event} if isinstance(event, str) else event
        name = e.get("name", e.get("kernel_type"))
        kind = e.get("name_kind") or (
            "profile" if "name" in e or ctx.get("synthetic") else "kernel"
        )
        info = registry().lookup(name, kind, ctx)
        duration = e.get("duration_us")
        if duration not in (None, ""):
            duration = float(duration)
            if not math.isfinite(duration) or duration < 0:
                raise ValueError("invalid duration_us")
        else:
            duration = None
        model, level = model_type(info, store, ctx)
        rows.append(
            dict(
                info,
                event_id=e.get("event_id", i),
                duration_us=duration,
                model_type=model,
                model_level=level,
            )
        )
    return dict(registry_version=registry().version, rows=rows, metrics=coverage(rows))


def markdown(result, synthetic):
    metrics = result["metrics"]

    def pct(x):
        return f"{100*x:.2f}%" if x is not None else "N/A"

    lines = [
        "# Operator Registry · " + ("合成样例" if synthetic else "输入记录"),
        "",
        f"实例 {metrics['instances']}，带时延 {metrics['timed_instances']}。未提供时延时不估算加权结果。",
        "",
        "|指标|按实例|按已知时延|",
        "|---|---:|---:|",
    ]
    for key, label in [
        ("name_coverage", "名称覆盖"),
        ("category_coverage", "已审核类别覆盖"),
        ("extractor_coverage", "提取器覆盖"),
        ("unknown_ratio", "未识别比例"),
    ]:
        m = metrics[key]
        lines.append(f"|{label}|{pct(m['instances'])}|{pct(m['time_weighted'])}|")
    lines += [
        "",
        "|原名|标准名 / 匹配|命名空间|功能分类 / 来源|性能类别 / 状态|提取器|现有模型类型 / 层级|回退顺序|",
        "|---|---|---|---|---|---|---|---|",
    ]
    sources = {}
    for r in result["rows"]:
        refs = []
        for s in r["sources"] + r["knowledge_cards"]:
            url = (
                s["repo"] + "/blob/" + s["revision"] + "/" + s["path"]
                if s["repo"] != "local"
                else s["path"]
            )
            ref = sources.setdefault(url, len(sources) + 1)
            refs.append(f"[{ref}]({url})")
        model = (
            (r["model_type"] + " / " + r["model_level"]) if r["model_type"] else "无"
        )
        values = [
            r["raw_name"],
            f"{r['standard_name'] or '—'} / {r['match']}",
            r["name_kind"],
            (r["official_category"] or "—") + " " + " ".join(refs),
            r["category"] + " / " + r["classification_status"],
            r["extractor"] or "—",
            model,
            " → ".join(r["fallback"]),
        ]
        lines.append(
            "|"
            + "|".join(str(v).replace("|", "&#124;").replace("\n", " ") for v in values)
            + "|"
        )
    lines += [
        "",
        "模型列展示匹配环境中的模型清单。实际使用还需特征兼容，未执行时延预测。reviewed 表示项目审核的分类，未验证 910C 性能。",
        "",
        f"注册表版本 `{result['registry_version']}`",
    ]
    return "\n".join(lines)


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--input", type=Path)
    parser.add_argument("--knowledge", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    path = a.input or ROOT / "examples/profile.json"
    data = read(path)
    synthetic = isinstance(data, dict) and data.get(
        "synthetic", data.get("context", {}).get("synthetic", False)
    )
    store = None
    if a.knowledge:
        from M5_training.trainer import load_store

        store = load_store(a.knowledge / "performance_models")
    elif a.demo:
        from common.demo import FIX, split
        from M5_training.trainer import train_models

        store = train_models(read(FIX / "features.json"), split, {})
    result = analyze(data, store)
    m = result["metrics"]
    warnings = []
    if m["timed_instances"] != m["instances"]:
        warnings.append("missing durations excluded from time weighting")
    report(a.out, result, path, start, synthetic, m, warnings)
    write(a.out / "operators.csv", result["rows"])
    write(a.out / "report.md", markdown(result, synthetic))
    write(
        a.out / "candidates.json",
        [r for r in result["rows"] if r["classification_status"] != "reviewed"],
    )
    print(m)


if __name__ == "__main__":
    main()
