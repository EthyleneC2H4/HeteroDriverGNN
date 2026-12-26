import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "results/repeated"))
from check_controls import validate_inputs, interval, holm
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t


def test_interval():
    q = np.array([0.003, 0.001, 0.005, 0.004, 0.004, 0.008, 0.009, -0.004, 0.01, -0.001])
    m, se, lo, hi, p = interval(q, 0.25)
    assert abs(m - q.mean()) < 1e-11 and np.isclose(se, 0.35**0.5 * q.std(ddof=1))
    assert np.isclose(lo, m - t.ppf(0.975, 9) * se) and np.isclose(p, t.sf(abs(m / se), 9) * 2)
    assert np.allclose(holm([0.48, 0.41, 0.002]), [0.82, 0.82, 0.006])
    with pytest.raises(ValueError):
        interval(q[1:], 0.25)


def test_bad_partitions():
    with pytest.raises(ValueError):
        validate_inputs(pd.DataFrame(), pd.DataFrame())
