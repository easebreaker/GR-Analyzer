from pathlib import Path

FIX = Path(__file__).resolve().parents[1] / "data/fixtures"
stages = {"A": ["n0", "n1"], "B": ["n2", "n3", "n4"]}
split = {
    "train": [8, 16, 32, 48, 64, 96, 160, 256],
    "calibration": [24, 128],
    "test": [192, 224],
}


def context(L=16):
    return dict(
        run_id=f"demo-{L}",
        model_id="toy",
        graph_id="toy",
        device_id="cpu_sim",
        execution_mode="serial",
        software_version="1",
        parallel_degree=1,
        strategy="serial",
        input_spec={"L": L},
        synthetic=True,
    )
