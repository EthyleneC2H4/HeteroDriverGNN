import pytest, numpy as np
from checkpoint_replay import compare_probs


def test_validation():
    y = np.array([0, 0, 1, 0, 1, 1])
    p = np.arange(6) / 7.0
    state = compare_probs(p, p + 1e-7, y)
    assert state["max_abs_error"] < 2e-7 and state["abs_ap_error"] == 0
    for variant in (p + 1e-3, p[:-1], p * np.nan, p[::-1]):
        with pytest.raises(ValueError):
            compare_probs(p, variant, y)
