import math, time, json
from collections import defaultdict
from common.io import report, write
from common.schemas import VERSION
from .latency_eval import latency
from .mapping_eval import mapping
from .fallback_eval import fallback
from .boundary_eval import planning
from .tolerance_eval import tolerance


def index(rows):
    data = {}
    for r in rows:
        key = (
            r["granularity"],
            r["object_id"],
            json.dumps(r.get("context"), sort_keys=True),
        )
        if key in data:
            raise ValueError("duplicate observation")
        y = r["latency_us"]
        s = r.get("safe_latency_us", y)
        if not (math.isfinite(y) and math.isfinite(s) and 0 <= y <= s):
            raise ValueError("invalid latency")
        data[key] = r
    return data


def evaluate(predictions, ground_truth, experiment_config):
    start = time.perf_counter()
    c = experiment_config
    p = index(predictions)
    t = index(ground_truth or [])
    if t and p.keys() != t.keys():
        raise ValueError("mismatched IDs or conditions")
    result = dict(
        schema_version=VERSION,
        run_id=c.get("run_id", "evaluation"),
        n=len(p),
        mapping=mapping(c.get("mapping", [])),
        status="evaluated" if t else "missing_truth",
        metrics={},
        **planning(c),
    )
    groups = defaultdict(list)
    for key in t:
        groups[key[0]].append((p[key], t[key]))
    for name, pairs in groups.items():
        result["metrics"][name] = {
            **latency(pairs),
            **fallback(pairs),
            **tolerance(pairs, c.get("slo_us") if name == "e2e" else None),
        }
    result["hypotheses"] = []
    if any(m["mae_us"] > 1e-8 for m in result["metrics"].values()):
        result["hypotheses"].append(
            "Check M3 attribution, M4 features, M5 fit and M6 overhead accounting. Cause unverified."
        )
    result["elapsed_s"] = time.perf_counter() - start
    return result


def save(out, result, source, start, synthetic):
    report(out, result, source, start, synthetic, result)
    rows = []
    for mode, experiment in result.get("experiments", {"default": result}).items():
        for level, m in experiment["metrics"].items():
            rows.append(dict(mode=mode, level=level, **m))
    write(out / "metrics.csv", rows)
    write(
        out / "report.md",
        "# GR Analyzer · "
        + ("synthetic" if synthetic else "real")
        + "\n\n|Mode|Level|N|MAE (us)|MAPE|Safe coverage|\n|---|---|---|---|---|---|\n"
        + "".join(
            f"|{r['mode']}|{r['level']}|{r['n']}|{r['mae_us']:.6g}|{r['mape']}|{r.get('tolerance_coverage')}|\n"
            for r in rows
        )
        + "\nDetails and diagnostic hypotheses in report.json.\n",
    )
