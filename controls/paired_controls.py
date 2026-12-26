"""Replay paired contrasts from the two sealed run tables and stored partitions."""

import argparse, csv, json, io, math
from pathlib import Path
import numpy as np
from control_protocol import ARMS, COUNTS, make, EVAL
import design
from design import require, encoded, digest
from analysis import as_csv, paired, holm
from vault import atomic

FOLDS = [(r, f) for r in (1, 2) for f in range(1, 6)]
SEEDS = (72, 1, 2)
SIX = ("attention", "dropedge", "graphmae", "focal", "matched", "static")


def as_index(data, plan, controls):
    lookup = {}
    tasks = {j["key"]: j for j in plan["jobs"]}
    require(len(data) == len(tasks), "wrong grid size")
    for row in data:
        j = tasks.pop(row.get("key"), None)
        require(
            j and all(str(row.get(k)) == str(v) for k, v in j.items()),
            "unknown, duplicate or unpaired run",
        )
        require(row["part"] == "test" and row["profile"] == "formal", "diagnostic scores")
        r, f, s, m = j["repeat"], j["fold"], j["seed"], j["method"]
        test = 597 if f <= 3 else 596
        require(int(row["n_test"]) == test and int(row["n_train"]) == 8265 - 239 - test, "sizes")
        if controls:
            require(
                int(row["parameters"]) == COUNTS[m] and int(row["n_scored"]) == test,
                "control mismatch",
            )
        if m == "gate":
            require(int(row["parameters"]) == 49864, "gate size")
        d = {metric: float(row[metric]) for metric in ["ap", "auroc", "precision20", "hits20"]}
        require(
            all(np.isfinite(v) for v in d.values())
            and all(0 <= d[k] <= 1 for k in ("ap", "auroc", "precision20")),
            "score",
        )
        require(d["hits20"].is_integer() and d["hits20"] / 20 == d["precision20"], "hits")
        d.update(
            epochs=int(row["epochs"]),
            best_epoch=int(row["best_epoch"]),
            n_train=int(row["n_train"]),
            n_test=test,
            parameters=int(row["parameters"]),
        )
        require(1 <= d["best_epoch"] <= d["epochs"] <= 2000, "epoch range")
        lookup[r, f, s, m] = d
    require(not tasks, "missing jobs")
    return lookup


def avg(x):
    return float(np.mean(x))


def adjust(rows):
    for row, p in zip(rows, holm([t["p"] for t in rows])):
        row["p_holm"] = p
    return rows


def test_delta(d, control, ratio):
    require(len(d) == 10, "need all ten folds")
    return dict(
        control=control,
        ratio=ratio,
        **paired(d, ratio),
        positive_folds=sum(v > 0 for v in d),
        repeat1=avg(d[:5]),
        repeat2=avg(d[5:])
    )


def compute(parent_rows, control_rows):
    obs = as_index(parent_rows, design.protocol("formal"), False)
    obs.update(as_index(control_rows, make("formal"), True))
    stats = []
    folds = []
    sensitivity = []
    alltest = []
    for m in ("baseline", "gate", "matched", "static"):
        data = [obs[r, f, s, m] for r, f in FOLDS for s in SEEDS]
        require(len(set(x["parameters"] for x in data)) == 1, "model size changed")
        stats.append(
            dict(
                method=m,
                parameters=data[0]["parameters"],
                n_runs=len(data),
                **{v: avg([x[v] for x in data]) for v in ["ap", "auroc", "hits20", "precision20"]},
                sd_ap=float(
                    np.std([avg([obs[r, f, s, m]["ap"] for s in SEEDS]) for r, f in FOLDS], ddof=1)
                ),
                cap=sum(x["epochs"] == 2000 for x in data),
                best_median=np.median([x["best_epoch"] for x in data])
            )
        )
    actual = avg(
        [obs[r, f, 72, "gate"]["n_test"] / obs[r, f, 72, "gate"]["n_train"] for r, f in FOLDS]
    )
    for m in SIX:
        records = []
        for r, f in FOLDS:
            a, b = ([obs[r, f, seed, v] for seed in SEEDS] for v in ("gate", m))
            d = {
                k: avg([x[k] - y[k] for x, y in zip(a, b)])
                for k in ("ap", "auroc", "hits20", "precision20")
            }
            records.append(
                dict(
                    control=m,
                    repeat=r,
                    fold=f,
                    gate_ap=avg([x["ap"] for x in a]),
                    control_ap=avg([x["ap"] for x in b]),
                    **d
                )
            )
        delta = [x["ap"] for x in records]
        main = test_delta(delta, m, 0.25)
        main["positive_seed_pairs"] = sum(
            obs[r, f, s, "gate"]["ap"] > obs[r, f, s, m]["ap"] for r, f in FOLDS for s in SEEDS
        )
        main.update(
            {"delta_" + v: avg([x[v] for x in records]) for v in ("auroc", "hits20", "precision20")}
        )
        alltest.append(main)
        if m in ARMS:
            folds.extend(records)
            sensitivity.append(test_delta(delta, m, actual))
    two = adjust([dict(x) for x in alltest if x["control"] in ARMS])
    return dict(
        control_summary=stats,
        control_folds=folds,
        control_contrasts=two,
        control_sensitivity=adjust(sensitivity),
        six_contrasts=adjust(alltest),
    )


def tail_weights(y, degree, disagreement):
    y = np.asarray(y)
    inside = np.asarray(degree) >= 5
    h = np.asarray(disagreement, dtype=float)
    require(
        set(y) == {0, 1}
        and len(degree) == len(y) == len(h)
        and np.isfinite(h[inside]).all()
        and np.all((h[inside] >= 0) & (h[inside] <= 1)),
        "invalid subgroup scores",
    )
    low, high = np.zeros(len(y)), np.zeros(len(y))
    for c in [0, 1]:
        ix = np.flatnonzero(inside & (y == c))
        require(len(ix) > 0, "class missing")
        _, group, n = np.unique(h[ix], return_inverse=True, return_counts=True)
        left = n.cumsum() - n
        for w, start in [(low, left), (high, len(ix) - left - n)]:
            w[ix] = np.clip((len(ix) / 3 - start) / n, 0, 1)[group]
            require(abs(w[ix].sum() - len(ix) / 3) < 1e-7, "fractional weights")
    return low, high


def group_contrasts(rows):
    tests = []
    require(len(rows) == 60, "missing subgroup runs")
    records = {(int(z["repeat"]), int(z["fold"]), int(z["seed"]), z["method"]): z for z in rows}
    require(
        set(records) == {(r, f, s, m) for r, f in FOLDS for s in SEEDS for m in ARMS},
        "bad subgroup grid",
    )
    for m in ARMS:
        hg, lg = [], []
        for r, f in FOLDS:
            d = [records[r, f, s, m] for s in SEEDS]
            for where, bucket in [("high", hg), ("low", lg)]:
                x, y = [
                    np.array([float(v[where + "_" + a]) for v in d]) for a in ("gate", "control")
                ]
                require(np.all((x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)), "invalid group AP")
                bucket.append(avg(x - y))
        tests.append(
            dict(
                high_advantage=avg(hg),
                low_advantage=avg(lg),
                **test_delta([a - b for a, b in zip(hg, lg)], m, 0.25)
            )
        )
    return adjust(tests)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("controls", type=Path)
    p.add_argument("--groups", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    results = compute(read(args.parent), read(args.controls))
    if args.groups:
        results["control_interactions"] = group_contrasts(read(args.groups))
    for name, rows in results.items():
        atomic(args.output / (name + ".csv"), as_csv(rows))
    print("Compared two controls in ten matched folds. Tables written:", len(results))


if __name__ == "__main__":
    main()
