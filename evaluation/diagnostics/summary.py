"""Aggregate exploratory contrasts. AP effects are Gate minus comparator."""

from auditlib import root, check, folds, seeds, paired_grid, holm, thirds
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pathlib import Path

tables = root / "tables"
report = root.parent / "runs/formal/report"
methods = ["gate", "attention", "dropedge", "graphmae", "focal"]


def save(df, fname):
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    df.to_csv(tables / (fname + ".csv"), index=False)
    return df


def metric(y, p, w):
    check(np.isfinite(p).all() and len(y) == len(p) == len(w) and min(w) >= 0, "invalid data")
    ap = average_precision_score(y, p, sample_weight=w)
    errors = (p - y) ** 2
    loss = 0.5 * sum(np.average(errors[y == c], weights=w[y == c]) for c in (0, 1))
    return np.array([ap, loss])


def gain(a, b):
    return np.array([a[0] - b[0], b[1] - a[1]])


def paired_runs(series):
    return paired_grid([(r, f, s, x) for (r, f, s), x in series.items()])


def rankings():
    z = pd.read_csv(report / "runs.csv")
    all_scores = z.pivot(index=["repeat", "fold", "seed"], columns="method", values="ap")
    check(
        z.shape[0] == 210
        and len(all_scores) == 30
        and not all_scores.isna().any().any()
        and (z.groupby(["repeat", "fold"]).split_hash.nunique() == 1).all(),
        "grid",
    )
    scores = all_scores.groupby(level=[0, 1]).mean()
    order = scores[methods].rank(axis=1, ascending=False, method="min")
    ranks = []
    for m in methods:
        ranks.append(
            dict(
                method=m,
                mean_ap=scores[m].mean(),
                n_first=int((order[m] == 1).sum()),
                mean_rank=order[m].mean(),
                median_rank=order[m].median(),
                n_first_jobs=int((all_scores[methods].idxmax(axis=1) == m).sum()),
            )
        )
    r = save(pd.DataFrame(ranks).sort_values("mean_ap", ascending=False), "rankings")
    diffs = {}
    for m in ["baseline"] + methods[1:]:
        x = all_scores.gate - all_scores[m]
        d = paired_runs(x)
        d["n_wins_by_seed"] = int((x > 0).sum())
        for s in seeds:
            d[f"seed_{s}"] = x.xs(s, level="seed").mean()
        diffs[m] = dict(against=m, **d)
    for m, value in zip(methods[1:], holm([diffs[k]["p"] for k in methods[1:]])):
        diffs[m]["p_holm"] = value
        diffs[m]["family"] = "vs_four_other_extensions"
    old = pd.read_csv(report / "contrasts.csv").set_index("method").loc["gate"]
    for field in ["p", "delta", "se"]:
        check(np.isclose(old[field], diffs["baseline"][field], atol=1e-12), field)
    diffs["baseline"].update(p_holm=old.p_holm, family="original_five_vs_baseline")
    d = save(list(diffs.values()), "comparisons")
    f = scores[["baseline", *methods, "emgnn"]].copy()
    f["gate_minus_base"] = f.gate - f.baseline
    f["gate_minus_attention"] = f.gate - f.attention
    f["winner"] = scores[methods].idxmax(axis=1)
    f["gate_rank"] = order.gate.astype(int)
    save(f.reset_index(), "fold_rank")
    print(r.round(6).to_string(index=False))
    print(
        d[
            [
                "against",
                "delta",
                "low",
                "high",
                "p",
                "p_holm",
                "wins",
                "n_wins_by_seed",
                "repeat1",
                "repeat2",
                "min_loo",
                "max_loo",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    print(
        f[["gate_minus_base", "gate_minus_attention", "winner", "gate_rank"]].round(5).to_string()
    )
    return all_scores


if __name__ == "__main__":
    rankings()
