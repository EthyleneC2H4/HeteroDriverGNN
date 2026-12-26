"""Compute the label disagreement groups only after freezing all predictions."""

from auditlib import root, check, folds, seeds, holm, thirds
from summary import save, metric, gain, rankings, paired_runs, tables
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def groups(y, h, d, minimum, mode):
    mask = d >= minimum
    if mode == "degree":
        b = np.floor(np.log2(np.maximum(1, d))).astype(int)
    else:
        b = None
    low, high = thirds(y, h, mask, b)
    for c in (0, 1):
        for w in (low, high):
            check(np.isclose(w[y == c].sum(), mask[y == c].sum() / 3), "thirds prevalence")
    return {"eligible": mask.astype(float), "low": low, "high": high}


def run():
    all_scores = rankings()
    replay = pd.read_csv(tables / "replay.csv")
    check(len(replay) == 30 and replay.n.sum() == 17898, "incomplete replay")
    tests = [
        ("union5", "union", 5),
        ("union1", "union", 1),
        ("cpdb5", "cpdb", 5),
        ("degree", "union", 5),
    ]
    strata = []
    metrics = []
    resids = []
    global_obs = []
    for r, f in folds:
        ref = {}
        for s in seeds:
            data = dict(np.load(root / "work" / f"r{r}_f{f}_seed{s}.npz"))
            y = data["y"]
            base = dict(repeat=r, fold=f, seed=s)
            for name in ("test", "y", "union_d", "union_p", "cpdb_d", "cpdb_p"):
                check(
                    np.array_equal(ref.setdefault(name, data[name]), data[name], equal_nan=True),
                    name,
                )
            check(
                data["residual"].shape == (len(y), 3) and np.isfinite(data["residual"]).all(),
                "gate weights",
            )

            def evaluate(w):
                scores = {
                    m: metric(y, data[m], w)
                    for m in (
                        "baseline",
                        "gate",
                        "attention",
                        "native",
                        "mean",
                        "smooth",
                        "7001",
                        "7002",
                        "7003",
                    )
                }
                scores["shuffle"] = np.mean([scores[str(k)] for k in (7001, 7002, 7003)], axis=0)
                values = {m + "_ap": scores[m][0] for m in scores}
                for a, b in [
                    ("gate", "baseline"),
                    ("gate", "attention"),
                    ("native", "mean"),
                    ("native", "shuffle"),
                    ("native", "smooth"),
                ]:
                    ap, loss = gain(scores[a], scores[b])
                    values[b + "_benefit"] = ap
                    values[b + "_brier_benefit"] = loss
                return values

            gv = evaluate(np.ones(len(y)))
            for name in ("gate", "attention", "baseline"):
                check(abs(gv[name + "_ap"] - all_scores.loc[(r, f, s), name]) < 1e-11, name)
            global_obs.append(dict(**base, **gv))
            for name, k, minimum in tests:
                d, p = data[k + "_d"], data[k + "_p"]
                h = np.where(y == 1, 1 - p, p)
                for group, w in groups(y, h, d, minimum, name).items():
                    m = evaluate(w)
                    metrics.append(dict(**base, definition=name, group=group, **m))
                    for label in (0, 1):
                        rows = (w > 0) & (y == label)
                        ww = w[rows]

                        def avg(x):
                            return float(np.average(x[rows], weights=ww))

                        if s == seeds[0]:
                            strata.append(
                                dict(
                                    repeat=r,
                                    fold=f,
                                    definition=name,
                                    group=group,
                                    label=label,
                                    class_total=int(np.sum(y == label)),
                                    weight=ww.sum(),
                                    distinct_nonzero=int(rows.sum()),
                                    opposite=avg(h),
                                    n_train_neighbours=avg(d),
                                )
                            )
                        residual = data["residual"]
                        resids.append(
                            dict(
                                **base,
                                definition=name,
                                group=group,
                                label=label,
                                layer1=avg(residual[:, 0]),
                                layer2=avg(residual[:, 1]),
                                layer3=avg(residual[:, 2]),
                                mean_residual=avg(residual.mean(1)),
                                raw_gate_brier=avg((data["gate"] - y) ** 2),
                                raw_base_brier=avg((data["baseline"] - y) ** 2),
                            )
                        )
    a = save(metrics, "subgroup_runs")
    g = save(global_obs, "perturbation_runs")
    c = save(strata, "coverage")
    res = save(resids, "residual_weights")
    save(
        a.groupby(["definition", "group"])
        .mean(numeric_only=True)
        .drop(columns=["repeat", "fold", "seed"])
        .reset_index(),
        "group_summary",
    )
    tab = save(
        c.groupby(["definition", "group", "label"])
        .agg(
            weight=("weight", "sum"),
            total=("class_total", "sum"),
            opposite=("opposite", "mean"),
            n_train_neighbours=("n_train_neighbours", "mean"),
        )
        .reset_index(),
        "coverage_summary",
    )
    rr = save(
        res.groupby(["definition", "group", "label"])
        .mean(numeric_only=True)
        .drop(columns=["repeat", "fold", "seed"])
        .reset_index(),
        "residual_summary",
    )
    fr = []
    for name, k, m in tests:
        st = a[a.definition == name].set_index(["repeat", "fold", "seed", "group"]).sort_index()
        for ref in ["baseline", "mean", "attention", "shuffle", "smooth"]:
            for metric_name in ["ap", "brier"]:
                fld = ref + ("_benefit" if metric_name == "ap" else "_brier_benefit")
                z = st[fld].unstack("group")
                delta = z.high - z.low
                paired = paired_runs(delta)
                fr.append(
                    dict(
                        definition=name,
                        ref=ref,
                        metric=metric_name,
                        mean_high=z.high.mean(),
                        mean_low=z.low.mean(),
                        **paired,
                    )
                )
    interactions = pd.DataFrame(fr)

    def adjust(df, ix):
        df.loc[ix, "p_holm"] = holm(df.loc[ix, "p"].values)

    adjust(
        interactions,
        (interactions.definition == "union5")
        & (interactions.metric == "ap")
        & interactions.ref.isin(["baseline", "mean"]),
    )
    save(interactions, "interactions")
    z = g.set_index(["repeat", "fold", "seed"])
    gg = pd.DataFrame(
        [
            dict(
                ref=k,
                ap_native=z.native_ap.mean(),
                ap_altered=z[k + "_ap"].mean(),
                **paired_runs(z[k + "_benefit"]),
            )
            for k in ["mean", "shuffle", "smooth"]
        ]
    )
    adjust(gg, gg.ref.isin(["mean", "shuffle"]))
    save(gg, "intervention_summary")
    fold_means = (
        a.groupby(["definition", "repeat", "fold", "group"])
        .mean(numeric_only=True)
        .drop(columns="seed")
        .reset_index()
    )
    save(fold_means, "by_fold")
    print("Replay errors:", replay[["max_abs_error", "abs_ap_error"]].max().to_dict())
    for df in (
        gg,
        tab[tab.definition == "union5"],
        interactions[
            (interactions.definition == "union5")
            | ((interactions.ref.isin(["mean", "baseline"])) & (interactions.metric == "ap"))
        ],
        rr[rr.definition == "union5"],
    ):
        print(df.round(6).to_string(index=False))


if __name__ == "__main__":
    run()
