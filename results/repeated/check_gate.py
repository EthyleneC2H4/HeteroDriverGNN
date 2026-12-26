"""Standalone checks of exported summaries from the accompanying fold/run tables."""

from pathlib import Path
from statistics import mean, stdev
from math import sqrt
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import t


def eq(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


def read(name):
    return pd.read_csv(Path(__file__).resolve().parent / "gate" / (name + ".csv"))


def stats(x, record):
    assert len(x) == 10
    se = stdev(x) * sqrt(0.35)
    v = mean(x)
    eq(
        [
            v,
            v - t.ppf(0.975, 9) * se,
            v + t.ppf(0.975, 9) * se,
            sum(np.array(x) > 0),
            2 * t.sf(abs(v) / se, 9),
        ],
        [record.delta, record.low, record.high, record.wins, record.p],
    )


def family(df):
    records = df.sort_values("p")
    high = 0.0
    for i, r in enumerate(records.itertuples()):
        high = max(high, min(1, r.p * (len(records) - i)))
        eq(high, r.p_holm)


def main():
    f = read("fold_rank")
    ext = ["gate", "attention", "dropedge", "graphmae", "focal"]
    assert len(f) == 10 and (f.winner == f[ext].idxmax(axis=1)).all()
    comp = read("comparisons")
    for row in comp.itertuples():
        stats((f.gate - f[row.against]).tolist(), row)
    family(comp[comp.against != "baseline"])
    print("Fold winners and gate contrasts verified.")
    p = read("perturbation_runs")
    r = read("replay")
    assert len(r) == len(p) == 30 and r.n.sum() == 17898 and r.max_abs_error.max() < 8.35e-7
    assert not r.duplicated(["repeat", "fold", "seed"]).any()
    eq(p.shuffle_ap, (p["7001_ap"] + p["7002_ap"] + p["7003_ap"]) / 3)
    eq(p.native_ap, p.gate_ap)
    h = read("intervention_summary")
    u = p.groupby(["repeat", "fold"]).mean(numeric_only=True)
    for row in h.itertuples():
        stats((u.native_ap - u[row.ref + "_ap"]).tolist(), row)
    family(h[h.ref != "smooth"])
    print("30 replay checks and all intervention contrasts verified.")
    d = read("subgroup_runs")
    assert (
        len(d) == 360 and not d.duplicated(["repeat", "fold", "seed", "definition", "group"]).any()
    )
    eq(d.shuffle_ap, (d["7001_ap"] + d["7002_ap"] + d["7003_ap"]) / 3)
    records = read("interactions")
    for row in records.itertuples():
        b = (
            d[d.definition == row.definition]
            .groupby(["repeat", "fold", "group"])
            .mean(numeric_only=True)
        )
        if row.metric == "ap":
            native = "gate" if row.ref in ["baseline", "attention"] else "native"
            diff = b[native + "_ap"] - b[row.ref + "_ap"]
        else:
            diff = b[row.ref + "_brier_benefit"]
        v = diff.unstack()
        eq([v.high.mean(), v.low.mean()], [row.mean_high, row.mean_low])
        stats((v.high - v.low).tolist(), row)
    family(records[records.p_holm.notna()])
    cov = read("coverage")
    v = cov.pivot(index=["definition", "repeat", "fold", "label"], columns="group", values="weight")
    eq(v.high, v.low)
    eq(v.high * 3, v.eligible)
    assert v.loc["union5", "eligible"].sum() == 5317
    print(
        "Class weights, all 40 interaction rows and the exploratory two-test correction verified."
    )


if __name__ == "__main__":
    main()
