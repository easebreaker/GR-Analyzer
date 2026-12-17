from common.demo import FIX, context
from common.io import read
from ..extractor import extract_op_features, extract_kernel_features
import pytest


def test_op():
    g = read(FIX / "graph.json")
    f = extract_op_features(g)[0]["features"]
    assert f == dict(numel=128, logical_bytes=448, flops=1024)
    assert (
        extract_kernel_features(read(FIX / "profile.json")["kernel_events"], context())[
            0
        ]["features"]
        == f
    )


def test_extra():
    def one(op, s):
        return extract_kernel_features(
            [dict(kernel_type=op, event_id="e", shape=s, dtype="float16")], context()
        )[0]["features"]

    assert one("Gather", [[4, 5], [3], [3, 5]])["index_count"] == 3
    assert one("AllReduce", [[4, 5]])["message_bytes"] == 40
    assert one("MatMul", [[2, 3, 4], [4, 5], [2, 3, 5]])["flops"] == 240
    assert one("MatMul", [[32, 4], [4, 8], [32, 8]]) == dict(
        numel=256, logical_bytes=832, flops=2048
    )
    with pytest.raises(ValueError):
        one("MatMul", [[1, 2], [4, 4], [1, 4]])
