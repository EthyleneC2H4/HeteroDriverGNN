"""Independent checks of the secondary analyses using only the supplied summary data.

With Python 3.12, scipy, numpy and pandas run python3 check_controls.py in Data/.
The optional first argument points to Data/. No raw features or weights are needed.
"""

from pathlib import Path
import sys
from math import sqrt
from statistics import mean, stdev
from itertools import product
import pandas as pd
import numpy as np
from scipy.stats import t

families = ("matched", "static")
key = ["repeat", "fold", "seed"]
metrics = ["ap", "auroc", "hits20", "precision20"]


def require(v, msg):
    if not v:
        raise ValueError(msg)


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-9)


def interval(folds, r):
    a = list(map(float, folds))
    require(len(a) == 10 and np.isfinite(a).all(), "expected ten finite fold means")
    m = mean(a)
    se = stdev(a) * sqrt(0.1 + r)
    if np.ptp(a) < 1e-14:
        return (m, 0.0, np.nan, np.nan, 1.0)
    d = t.ppf(0.975, 9) * se
    return m, se, m - d, m + d, 2 * t.cdf(-abs(m / se), 9)


def holm(ps):
    result = [None] * len(ps)
    v = 0.0
    for i, j in enumerate(sorted(range(len(ps)), key=lambda k: ps[k])):
        v = max(v, min(1.0, (len(ps) - i) * ps[j]))
        result[j] = v
    return result


def validate_inputs(old, new):
    expected = set(product((1, 2), range(1, 6), (1, 2, 72)))
    require(len(old) == 210 and len(new) == 60, "incomplete study")
    for data, methods in (
        (old, ["baseline", "gate", "attention", "dropedge", "graphmae", "focal", "emgnn"]),
        (new, families),
    ):
        require(set(data.method) == set(methods) and data.key.nunique() == len(data), "bad arms")
        require(set(data.part) == {"test"} and set(data.profile) == {"formal"}, "wrong endpoint")
        require(not data.duplicated(key + ["method"]).any(), "duplicate run")
        for m in methods:
            block = data[data.method == m]
            require(
                set(block[key].itertuples(index=False, name=None)) == expected, "incomplete arm"
            )
        require(
            data[["ap", "precision20", "auroc"]].map(lambda z: 0 <= z <= 1).all().all(),
            "invalid metric",
        )
        equal(data.hits20 / 20, data.precision20)
        require(
            (data.best_epoch <= data.epochs).all() and (data.epochs <= 2000).all(), "bad epochs"
        )
    both = pd.concat([old, new], ignore_index=True)
    require(
        both.split_hash.nunique() == 10
        and (both.groupby(["repeat", "fold"])[["n_train", "n_test", "split_hash"]].nunique() == 1)
        .all()
        .all(),
        "not matched",
    )
    require((new.n_scored == new.n_test).all(), "bad scores")
    for name, n in [("gate", 49864), ("baseline", 25096), ("matched", 49864), ("static", 25288)]:
        require(set(both.loc[both.method == name, "parameters"]) == {n}, "parameter count")
    return both


def test_family(data, deltas, r):
    ps = []
    require(set(data.control) == set(deltas) and len(data) == len(deltas), "wrong comparisons")
    for row in data.itertuples(index=False):
        diff = list(deltas[row.control])
        got = interval(diff, r)
        equal(got, [row.delta, row.se, row.ci_low, row.ci_high, row.p])
        equal(
            [row.positive_folds, row.repeat1, row.repeat2, row.ratio],
            [sum(z > 0 for z in diff), mean(diff[:5]), mean(diff[5:]), r],
        )
        ps.append(got[-1])
    equal(holm(ps), data.p_holm.values)


def main(root):
    old = pd.read_csv(root / "metrics/runs.csv")

    def read(name):
        return pd.read_csv(root / "controls" / (name + ".csv"))

    new = read("control_runs")
    d = validate_inputs(old, new)
    folds = d.groupby(["repeat", "fold", "method"])[metrics].mean()
    summary = read("control_summary")
    require(set(summary.method) == {"baseline", "gate", "matched", "static"}, "summary methods")
    for row in summary.itertuples():
        f = folds.xs(row.method, level="method")
        obs = d[d.method == row.method]
        equal(f.mean().values, [row.ap, row.auroc, row.hits20, row.precision20])
        equal(
            [f.ap.std(ddof=1), len(obs), (obs.epochs == 2000).sum(), obs.best_epoch.median()],
            [row.sd_ap, row.n_runs, row.cap, row.best_median],
        )
    all_ap = folds.ap.unstack()
    differences = {
        m: all_ap.gate - all_ap[m]
        for m in ("attention", "dropedge", "graphmae", "focal", "matched", "static")
    }
    delta = {m: differences[m] for m in families}
    test_family(read("control_contrasts"), delta, 0.25)
    test_family(read("control_sensitivity"), delta, float((new.n_test / new.n_train).mean()))
    test_family(read("six_contrasts"), differences, 0.25)
    per = read("control_folds")
    require(len(per) == 20, "fold count")
    for m in families:
        supplied = per[per.control == m].sort_values(["repeat", "fold"])
        equal(
            supplied[metrics].values,
            (folds.xs("gate", level="method") - folds.xs(m, level="method")).values,
        )
    print(
        "Verified 210 previous runs plus 60 controls, six contrasts, two primary-ratio secondary tests and their sensitivities."
    )
    mask = read("control_groups")
    require(len(mask) == 60 and set(mask.key) == set(new.key), "control groups")
    ref = pd.read_csv(root / "gate/subgroup_runs.csv")
    ref = ref[(ref.definition == "union5") & ref.group.isin(["high", "low"])]
    changes = {}
    for m in families:
        part = mask[mask.method == m].set_index(key).sort_index()
        for label in ("high", "low"):
            truth = ref[ref.group == label].set_index(key).sort_index()
            require(part.index.equals(truth.index), "subgroup order")
            equal(part[label + "_gate"], truth.gate_ap)
        group = part.groupby(level=[0, 1])[
            ["high_gate", "high_control", "low_gate", "low_control"]
        ].mean()
        changes[m] = (group.high_gate - group.high_control) - (group.low_gate - group.low_control)
    test_family(read("control_interactions"), changes, 0.25)
    w = read("static_coefficients")
    require(
        len(w) == 90
        and not w.duplicated(["key", "layer"]).any()
        and set(w.key) == set(new[new.method == "static"].key),
        "static grid",
    )
    require(
        ((w.min_g > 0) & (w.min_g <= w.mean_g) & (w.mean_g <= w.max_g) & (w.max_g < 1)).all(),
        "invalid gates",
    )
    chk = read("replay")
    require(
        set(chk.key) == set(new.key)
        and len(chk) == 60
        and chk.n.sum() == 35796
        and chk.max_abs_error.max() < 1e-4,
        "weight verification",
    )
    print(
        "Verified subgroup interactions, 90 channel-weight summaries and the 60-checkpoint replay record."
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
