from ..propagation import propagate
import pytest


def test_policy():
    assert propagate(29, 8, dict(e2e_margin=0.1)) == pytest.approx(31.9)
    assert propagate(29, 8, {}) == 37
    with pytest.raises(ValueError):
        propagate(29, 8, dict(e2e_margin=-0.1))
