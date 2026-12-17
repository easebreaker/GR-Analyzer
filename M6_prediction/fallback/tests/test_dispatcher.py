from ...model_resolver import resolve_and_predict
from common.demo import context, FIX
from common.io import read
from M5_training.trainer import train_models
from common.demo import split


def test_default():
    row = read(FIX / "features.json")[0]
    assert resolve_and_predict(row, {}, context())["latency_us"] == 100.0


def test_held_out():
    rows = [r for r in read(FIX / "features.json") if r["signature"] == "MatMulV3"]
    store = train_models(rows, split, {})
    row = rows[0]
    unseen = dict(row, signature="Novel")

    def infer(obj, c):
        return resolve_and_predict(obj, row["features"], c, store)

    assert infer(unseen, context())["fallback_level"] == "L2"
    assert (
        infer(dict(unseen, category="Unknown"), context())["model_source"]
        == "op_upperlimit"
    )
    assert infer(row, context(512))["domain_status"] == "extrapolated"
    assert infer(row, dict(context(), device_id="other"))["model_source"] == "default"
