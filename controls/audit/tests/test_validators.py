from pathlib import Path
import sys, pytest, csv, io, json, hashlib, zipfile
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from independent_controls import measures, checked_history, closed_grid, bundle, weighted_ap


def test_metrics_ties():
    data = np.random.default_rng(91)
    s = np.round(data.random(100), 1)
    y = data.integers(0, 2, size=len(s))
    a, b, c = measures(y, s)
    assert abs(a - average_precision_score(y, s)) < 1e-12
    assert abs(b - roc_auc_score(y, s)) < 1e-12
    assert c == y[np.argsort(-s, kind="stable")[:20]].sum()
    w = data.choice([0.0, 1 / 3, 1.0], size=len(s))
    assert np.isclose(weighted_ap(y, s, w), average_precision_score(y, s, sample_weight=w))


def test_earlystop():
    values = [3.0, 1.0, 1.0, 2.0, 0.1]

    def data(z):
        return [dict(phase="fit", epoch=i + 1, val_nll=v, loss=0.1) for i, v in enumerate(z)]

    m = dict(epochs=4, best_epoch=2, val_nll=1.0)
    checked_history(data(values[:4]), m, 5, 2)
    with pytest.raises(ValueError):
        checked_history(data(values), dict(epochs=5, best_epoch=5, val_nll=0.1), 5, 2)
    with pytest.raises(ValueError):
        checked_history(data(values[:4]), dict(epochs=4, best_epoch=3, val_nll=1.0), 5, 2)


def test_closed_grid():
    rows = [
        (m, r, f, s)
        for m in ["static", "matched"]
        for r in (1, 2)
        for f in range(1, 6)
        for s in (72, 1, 2)
    ]
    closed_grid(rows)
    with pytest.raises(ValueError):
        closed_grid(rows[:-1] + [rows[0]])


def test_tamper():
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("history.csv", "untrusted")
        z.writestr("SHA256.json", "{}")
    with pytest.raises(ValueError):
        bundle(f.getvalue())
