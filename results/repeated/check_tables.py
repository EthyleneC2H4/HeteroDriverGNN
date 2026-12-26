"""Recompute supplementary checks from the supplied tables. Run with Python 3.12 and SciPy."""

import csv
import math
from pathlib import Path
from itertools import product
from collections import defaultdict
from statistics import mean, stdev
from scipy.stats import t, spearmanr, false_discovery_control, hypergeom

BASE = Path(__file__).resolve().parent
methods = ["baseline", "gate", "attention", "dropedge", "graphmae", "focal", "emgnn"]
seeds = [72, 1, 2]


def read(path):
    with (BASE / (path + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def check(cond, tag):
    if not cond:
        raise ValueError(tag)


def near(a, b):
    check(math.isclose(float(a), float(b), abs_tol=1e-18, rel_tol=1e-9), (a, b))


def index(row):
    return int(row["repeat"]), int(row["fold"]), int(row["seed"]), row["method"]


def counts(row):
    return tuple(int(row[k]) for k in ("repeat", "fold", "seed"))


def run():
    runs = read("metrics/runs")
    grid = {index(x): x for x in runs}
    dim = list(product([1, 2], range(1, 6)))
    check(
        len(grid) == len(runs) == 210
        and set(grid) == set(product([1, 2], range(1, 6), seeds, methods)),
        "grid",
    )
    check(len({x["split_hash"] for x in runs}) == 10, "split count")
    av = {}
    for r, f in dim:
        check(
            len({grid[r, f, s, m]["split_hash"] for s, m in product(seeds, methods)})
            == 1,
            "split mismatch",
        )
        for m in methods:
            av[r, f, m] = mean(float(grid[r, f, s, m]["ap"]) for s in seeds)
    for x in read("metrics/summary"):
        scores = [av[r, f, x["method"]] for r, f in dim]
        near(mean(scores), x["ap"])
        near(stdev(scores), x["sd_fold_ap"])
    for fname, ratio in [
        ("contrasts", 0.25),
        ("sensitivity", mean(int(x["n_test"]) / int(x["n_train"]) for x in runs)),
    ]:
        bymethod = {x["method"]: x for x in read("metrics/" + fname)}
        pv = {}
        for m in methods[1:6]:
            d = [av[r, f, m] - av[r, f, "baseline"] for r, f in dim]
            row = bymethod[m]
            se = stdev(d) * math.sqrt(0.1 + ratio)
            half = t.ppf(0.975, 9) * se
            pv[m] = float(2 * t.sf(abs(mean(d) / se), 9))
            for k, v in dict(
                delta=mean(d),
                se=se,
                p=pv[m],
                ci_low=mean(d) - half,
                ci_high=mean(d) + half,
            ).items():
                near(v, row[k])
        biggest = 0.0
        for i, m in enumerate(sorted(pv, key=pv.get)):
            biggest = max(biggest, min(1, (5 - i) * pv[m]))
            near(biggest, bymethod[m]["p_holm"])
    print("Ten folds and 210 AP rows. Both sets of five Holm-adjusted tests verified.")
    lookup = {x["key"]: index(x) for x in runs}
    members = defaultdict(dict)
    labels = {}
    for row in read("metrics/top20_memberships"):
        idx = lookup[row["key"]]
        gene, y = int(row["within_fold_id"]), int(row["benchmark_label"])
        check(
            gene not in members[idx] and len(members[idx]) + 1 == int(row["rank"]), idx
        )
        check(
            y in (0, 1) and labels.setdefault((*idx[:2], gene), y) == y,
            "inconsistent label",
        )
        members[idx][gene] = y
    for idx in grid:
        check(
            len(members[idx]) == 20
            and sum(members[idx].values()) == int(grid[idx]["hits20"]),
            idx,
        )
    items = read("metrics/shortlists")
    check(
        len(items) == len({(*counts(z), z["reference"]) for z in items}) == 60,
        "comparisons",
    )
    for row in items:
        a = members[*counts(row), "gate"]
        b = members[*counts(row), row["reference"]]
        shared = len(a.keys() & b.keys())
        pos_in = sum(a[k] for k in a.keys() - b.keys())
        pos_out = sum(b[k] for k in b.keys() - a.keys())
        expected = dict(
            shared=shared,
            replaced=20 - shared,
            positive_in=pos_in,
            positive_out=pos_out,
            delta_hits=pos_in - pos_out,
        )
        check(all(int(row[k]) == v for k, v in expected.items()), row)
    items = read("metrics/seed_pairs")
    check(
        len(items) == 210 and len({tuple(r.values()) for r in items}) == 210,
        "seed pairs",
    )
    for row in items:
        r, f, m = int(row["repeat"]), int(row["fold"]), row["method"]
        a, b = [members[r, f, int(row["seed_" + letter]), m] for letter in "ab"]
        shared = len(a.keys() & b.keys())
        check(shared == int(row["shared"]) == 20 - int(row["replaced"]), row)
    print(
        "4,200 shortlist memberships. All 60 method pairs and 210 seed pairs verified."
    )
    profiles = defaultdict(dict)
    for row in read("attribution/mean_profiles"):
        group = profiles[row["cohort"], row["seed"], row["reference"]]
        check(row["feature"] not in group, "duplicate feature")
        group[row["feature"]] = float(row["mean_normalized"])
    check(
        len(profiles) == 27 and all(len(g) == 64 for g in profiles.values()), "profiles"
    )
    for file, n in [("reference_pairs", 27), ("checkpoint_pairs", 18)]:
        rows = read("attribution/" + file)
        check(len(rows) == n, file)
        for row in rows:
            a, b = [
                profiles[
                    row["cohort"],
                    row.get("seed", row.get("seed_" + i)),
                    row.get("reference", row.get("reference_" + i)),
                ]
                for i in "ab"
            ]
            check(a.keys() == b.keys(), row)
            near(spearmanr(list(a.values()), [b[f] for f in a]).statistic, row["rho"])
            first, second = [sorted(x, key=x.get, reverse=True)[:10] for x in (a, b)]
            check(
                len(set(first) & set(second)) == int(row["top10_overlap"])
                and first[0] == row["first_a"]
                and second[0] == row["first_b"],
                row,
            )
    print("27 IG profiles and 45 rank comparisons verified.")
    for file in ("hallmark_ora", "ora_filtered"):
        rows = read("diagnostics/" + file)
        check(len(rows) == 50, file)
        pv = [
            hypergeom.sf(
                int(x["overlap_count"]) - 1,
                int(x["universe_size"]),
                int(x["term_size_in_universe"]),
                int(x["selected_count"]),
            )
            for x in rows
        ]
        for x, p, q in zip(rows, pv, false_discovery_control(pv, method="bh")):
            near(x["p_value"], p)
            near(x["fdr_bh"], q)
        print(file, sum(float(r["fdr_bh"]) < 0.05 for r in rows), "of 50 below 0.05.")


if __name__ == "__main__":
    run()
