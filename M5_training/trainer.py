from pathlib import Path
import math, hashlib, json
import numpy as np
import sklearn
from common.io import read, write
from common.schemas import VERSION
from operator_registry import registry
from .dataset import length, partition
from .empirical import fit, predict
from .model_selection import select
from .category_training import groups
from .fallback_calibration import calibrate_fallback
from .tolerance_calibration import calibrate_tolerance


def save_store(store, path):
    write(Path(path) / "store.json", store)


def load_store(path):
    store = read(Path(path) / "store.json")
    if store["schema_version"] != VERSION:
        raise ValueError("schema mismatch")
    if store.get("registry_version") != registry().version:
        raise ValueError("operator registry changed, retrain the knowledge store")
    return store


def train_models(features, split_config, model_config):
    data = partition(features, split_config)
    reg = registry()
    data = [(k, reg.feature_row(r, training=True)) for k, r in data]
    skipped = sorted(
        {
            str(r["signature"])
            for k, r in data
            if k == "train" and r["category"] == "Unknown"
        }
    )
    store = dict(
        skipped_signatures=skipped,
        schema_version=VERSION,
        registry_version=registry().version,
        run_id=model_config.get("run_id", data[0][1]["context"]["run_id"]),
        models=[],
        fallback={},
        tolerance={},
        curves=[],
        split=split_config,
        sklearn=sklearn.__version__,
    )
    for m, subset in groups(data):
        train = [r for k, r in subset if k == "train"]
        keys = sorted(
            set.intersection(
                *[
                    {
                        k
                        for k, v in r["features"].items()
                        if isinstance(v, (int, float)) and math.isfinite(v)
                    }
                    for r in train
                ]
            )
        )
        if not keys:
            continue
        x = np.array([[r["features"][k] for k in keys] for r in train], float)
        y = np.array([r["label_us"] for r in train], float)
        lengths = [length(r) for r in train]
        kind, scores = select(x, y, lengths)
        mid = "m" + str(len(store["models"]))
        m.update(
            model_id=mid,
            version=VERSION,
            run_id=store["run_id"],
            schema_version=VERSION,
            artifact_path=f"store.json#/models/{len(store['models'])}",
            model_type=kind,
            feature_order=keys,
            weights=fit(kind, x, y),
            metrics=dict(cv_mae_us=scores),
            split_id=hashlib.sha256(
                json.dumps(split_config, sort_keys=True).encode()
            ).hexdigest()[:16],
            domain={k: [float(min(a)), float(max(a))] for k, a in zip(keys, x.T)},
            length_range=[min(lengths), max(lengths)],
        )
        store["models"].append(m)
        for split in ("train", "calibration", "test"):
            rows = [
                dict(
                    model_id=mid,
                    object_id=r["object_id"],
                    L=length(r),
                    split=split,
                    label_us=r["label_us"],
                    prediction_us=predict(m, r["features"]),
                )
                for k, r in subset
                if k == split
                and all(
                    isinstance(r["features"].get(f), (float, int))
                    and math.isfinite(r["features"][f])
                    for f in keys
                )
            ]
            if split == "calibration":
                store["fallback"][mid] = calibrate_fallback(rows)
                store["tolerance"][mid] = calibrate_tolerance(rows) if scores else None
            store["curves"].extend(rows)
            m["metrics"][split] = dict(
                n=len(rows),
                mae_us=(
                    float(
                        np.mean([abs(r["prediction_us"] - r["label_us"]) for r in rows])
                    )
                    if rows
                    else None
                ),
            )
    if model_config.get("out"):
        save_store(store, model_config["out"])
    return store
