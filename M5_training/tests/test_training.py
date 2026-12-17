import pytest
from common.demo import FIX, split
from common.io import read
from ..trainer import load_store, train_models, predict
from ..dataset import partition


def test_roundtrip(tmp_path):
    rows = [r for r in read(FIX / "features.json") if r["signature"] == "MatMulV3"]
    s = train_models(rows, split, dict(out=tmp_path))
    assert load_store(tmp_path) == s
    assert max(abs(r["prediction_us"] - r["label_us"]) for r in s["curves"]) < 1e-6
    assert s["models"][0]["model_type"] == "linear"


def test_split():
    with pytest.raises(ValueError):
        partition([], dict(split, test=[16]))


def test_low_support():
    row = read(FIX / "features.json")[0]
    assert train_models([row], split, {})["tolerance"]["m0"] is None
