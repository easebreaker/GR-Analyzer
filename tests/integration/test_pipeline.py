import subprocess, sys, pytest
from common.io import read
from common.demo import FIX
from common.schemas import validate


def test_end_to_end(tmp_path):
    def run(name, *extra):
        out = tmp_path / name
        subprocess.run(
            [sys.executable, name + ".py", "--demo", "--out", str(out), *extra],
            check=True,
        )
        return read(out / "result.json")

    training = run("train")
    assert training["rules"] == 5
    assert training["experiments"]["kernel"]["mapping"]["accuracy"] == 1
    assert training["experiments"]["kernel_without_overhead"]["metrics"]["e2e"][
        "mae_us"
    ] == pytest.approx(3)
    root = tmp_path / "train/knowledge"
    args = ["--knowledge", str(root)]
    pred = validate("GraphPrediction", run("predict", *args))
    assert pred["e2e_us"] == pytest.approx(68)
    assert pred["validation_status"] == "latency_only"
    assert len(pred["kernels"]) == 6
    for row in pred["nodes"]:
        validate("PredictionResult", row)
    extrap = run(
        "predict",
        *args,
        "--length",
        "320",
        "--reference",
        str(FIX / "extrapolation.json"),
    )
    assert extrap["domain_status"] == "extrapolated"
    assert extrap["validation_status"] == "validation_required"
    unknown = run("predict", *args, "--device", "unseen")
    assert unknown["fallback_counts"] == {"L3": 5}
    assert unknown["safe_e2e_us"] > unknown["e2e_us"] > 0
    new = run("predict", *args, "--onnx", str(FIX / "held_out.onnx"))
    assert new["unresolved_nodes"] == ["n2"]
    assert new["nodes"][2]["fallback_level"] == "L3"
    assert new["nodes"][2]["latency_us"] > 0
    assert new["calibration_status"] == "uncalibrated"
    table = run("plan", *args)["devices"]["cpu_sim"]
    assert [v["p"] for v in table["intervals"]] == [1, 2, 4, 8]
    assert all(r["status"] == "analysis_only" for r in table["rows"] if r["p"] > 1)


def test_blind_training_and_prediction(tmp_path):
    from common.io import write

    config = read("configs/demo.yaml")
    config["profiles"] = []
    for profile in read(FIX / "profiles.json"):
        for event in profile["kernel_events"]:
            event.pop("correlation_id")
        path = tmp_path / (profile["run_id"] + ".json")
        write(path, profile)
        config["profiles"].append(str(path))
    cfg = tmp_path / "run.json"
    write(cfg, config)
    for script in ("train", "predict"):
        args = [
            sys.executable,
            script + ".py",
            "--config",
            str(cfg),
            "--out",
            str(tmp_path / script),
        ]
        if script == "predict":
            args += ["--knowledge", str(tmp_path / "train/knowledge")]
        subprocess.run(args, check=True)
    training = read(tmp_path / "train/result.json")
    assert training["margins"]["kernel"] is None
    assert training["experiments"]["kernel"]["mapping"]["accuracy"] is None
    pred = read(tmp_path / "predict/result.json")
    assert pred["inferred_nodes"] == ["n0", "n1", "n2", "n3", "n4"]
    assert pred["e2e_us"] == pytest.approx(68)
    assert pred["validation_status"] == "validation_required"
    assert pred["calibration_status"] == "uncalibrated"
