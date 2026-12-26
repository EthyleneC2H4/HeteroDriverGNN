import numpy as np, pytest, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from derive import group_job, static_stats


def test_reference_mapping():
    y = np.repeat([0, 1], 6)
    s = np.linspace(0, 1, len(y))
    d = {
        "gate": s,
        "y": y,
        "test": np.arange(len(y)),
        "union_p": np.tile(np.linspace(0, 1, 6), 2),
        "union_d": np.repeat(6, len(y)),
    }
    v = group_job(d, s, y, np.arange(len(y)))
    assert all(v[c] == 1.0 for c in ["low_gate", "high_gate", "low_control", "high_control"])
    with pytest.raises(ValueError):
        group_job(d, s, 1 - y, np.arange(len(y)))
    with pytest.raises(ValueError):
        group_job(d, s, y, np.flip(np.arange(len(y))))


def test_static_statistics():
    rows = static_stats({f"hl_gates.{i}.logits": np.repeat(np.log(3.0), 64) for i in range(3)})
    assert len(rows) == 3 and all(abs(z["mean_g"] - 0.75) < 1e-10 for z in rows)
    with pytest.raises(ValueError):
        static_stats({})


def test_from_training_edges_only():
    from rebuild_membership import group_data
    import csv

    tests = [("a", "A"), ("b", "B")]
    tr = [("c", "C"), ("d", "D")]
    sp = {"train": tr, "test": tests, "validation": [("e", "E")]}
    truth = {tests[0]: 1, tests[1]: 0, tr[0]: 1, tr[1]: 0, ("e", "E"): 1}
    source = {tests[0]: set(tr) | {("e", "E"), tests[1]}, tests[1]: {tr[1]}}
    idx = {k: i for i, k in enumerate(tr + tests)}
    v = group_data(sp, source, truth, idx)
    assert v["test"].tolist() == [2, 3] and v["union_d"].tolist() == [2, 1]
    assert np.array_equal(v["union_p"], [0.5, 0])
    assert np.array_equal(v["y"], [1, 0])
