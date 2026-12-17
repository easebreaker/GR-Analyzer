import argparse, time
from common.demo import FIX, split, context
from common.io import read, report
from M5_training.trainer import train_models, load_store
from .predictor import predict_graph
from .model_resolver import resolve_and_predict


def example():
    from M3_mapping.rule_builder import build_rules

    g = read(FIX / "graph.json")
    _, rules = build_rules(g, read(FIX / "profile.json"))
    return (
        g,
        rules,
        train_models(read(FIX / "features.json"), split, {}),
        dict(context(), gap_us=2, boundary_us=1, e2e_margin=0.1),
    )


def main(case="graph"):
    start = time.perf_counter()
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--input")
    p.add_argument("--out", required=True)
    p.add_argument("--mode", default="kernel")
    a = p.parse_args()
    if a.demo:
        g, rules, models, c = example()
    else:
        cfg = read(a.input)
        g, rules, models, c = (
            cfg["graph"],
            cfg["rules"],
            load_store(cfg["knowledge"]),
            cfg["context"],
        )
    result = predict_graph(g, rules, models, c, a.mode)
    if case == "fallback":
        result["missing_rule"] = predict_graph(g, rules[:-1], models, c, "kernel")
        result["no_models"] = predict_graph(g, [], {}, c, "direct")
    elif case == "tolerance":
        result["local"] = predict_graph(
            g, rules, models, dict(c, e2e_margin=None), a.mode
        )
    report(
        a.out,
        result,
        a.input or FIX,
        start,
        c.get("synthetic", False),
        {k: result[k] for k in ("coverage", "e2e_us", "safe_e2e_us")},
        result["warnings"],
    )


if __name__ == "__main__":
    main()
