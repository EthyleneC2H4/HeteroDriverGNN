import sys, io, csv, copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pytest
from control_protocol import make, COUNTS
import design
from paired_controls import compute, group_contrasts, tail_weights


def cohort(tasks):
    # Deterministic fabricated unit-test data only, no model selection or result files.
    out = []
    for j in tasks:
        i = 5 * (j["repeat"] - 1) + j["fold"]
        m = j["method"]
        n = 597 if j["fold"] < 4 else 596
        ap = 0.5 + (0.001 * i if m == "gate" else 0.005 if m == "static" else 0)
        out.append(
            dict(
                **j,
                n_train=8265 - 239 - n,
                n_test=n,
                n_scored=n,
                profile="formal",
                part="test",
                ap=ap,
                auroc=0.6,
                hits20=12,
                precision20=0.6,
                parameters=COUNTS.get(m, 49864),
                best_epoch=121,
                epochs=371
            )
        )
    return out


def test_two_predefined_contrasts():
    rows = cohort(design.protocol("formal")["jobs"])
    new = cohort(make("formal")["jobs"])
    tables = compute(rows, new)
    tests = tables["control_contrasts"]
    assert len(tests) == 2 and [q["control"] for q in tests] == ["matched", "static"]
    assert np.isclose(tests[0]["delta"], 0.0055)
    assert np.isclose(tests[0]["se"], np.sqrt(0.35) * np.std(np.arange(1, 11) * 0.001, ddof=1))
    assert np.isclose(tests[1]["delta"], 0.0005)
    assert tests[0]["p_holm"] <= tests[1]["p_holm"]
    assert tests[0]["positive_folds"] == 10
    assert len(tables["six_contrasts"]) == 6
    assert len(tables["control_folds"]) == 20


@pytest.mark.parametrize(
    "field,bad",
    [
        ("split_hash", "wrong"),
        ("n_train", 1),
        ("part", "validation"),
        ("ap", float("nan")),
        ("parameters", 0),
        ("method", "gate"),
        ("seed", 120),
    ],
)
def test_reject_grid_corruption(field, bad):
    f = cohort(design.protocol("formal")["jobs"])
    g = cohort(make("formal")["jobs"])
    g[4][field] = bad
    with pytest.raises(ValueError):
        compute(f, g)


def test_missing_control():
    with pytest.raises(ValueError):
        compute(cohort(design.protocol("formal")["jobs"]), cohort(make("formal")["jobs"])[:-1])


def test_fractional_ties_prevalence():
    y = np.repeat([0, 1], 8)
    d = np.tile([2, 5, 6, 8, 8, 12, 14, 20], 2)
    h = np.tile([1, 0.1, 0.1, 0.1, 0.4, 0.5, 0.6, 0.9], 2)
    lo, hi = tail_weights(y, d, h)
    assert np.isclose(lo[1], 7 / 9) and np.isclose(lo[3], 7 / 9) and lo[0] == hi[0] == 0
    for c in [0, 1]:
        assert np.isclose(lo[y == c].sum(), hi[y == c].sum()) and np.isclose(
            hi[y == c].sum(), 7 / 3
        )


def test_group_interaction_sign():
    g = cohort(make("formal")["jobs"])
    for row in g:
        row.update(
            high_gate=0.5 + 0.01 * row["fold"], low_gate=0.7, high_control=0.4, low_control=0.65
        )
    out = group_contrasts(g)
    assert len(out) == 2 and np.isclose(out[0]["delta"], 0.08)
