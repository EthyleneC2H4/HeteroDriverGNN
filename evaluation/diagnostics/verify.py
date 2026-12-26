"""Second implementation of graph checks and weighted metrics. No training code."""

from pathlib import Path
import csv, numpy as np, json, h5py
from collections import defaultdict
from itertools import product
from statistics import mean, stdev
from math import sqrt
from scipy.stats import t
import pandas as pd

base = Path(__file__).resolve().parent
lib = base.parent


def read(name):
    return pd.read_csv(base / "tables" / (name + ".csv"))


def close(a, b):
    np.testing.assert_allclose(a, b, atol=5e-12, rtol=1e-11)


def obtain():
    splits = [json.loads(k.read_text()) for k in sorted((lib / "splits_v1").glob("r?_f?.json"))]
    assert len(splits) == 10
    targets = set(tuple(k) for sp in splits for k in sp["test"])
    labelled = {
        (row["record_id"], row["symbol"]): int(row["label"])
        for row in csv.DictReader((lib / "splits_v1/identifier_groups.csv").open())
    }
    selected = set(tuple(k) for part in ("train", "validation", "test") for k in splits[0][part])
    assert len(selected) == 8265 and len(targets) == 2983 and len(labelled) == 8640
    union = defaultdict(set)
    cp = defaultdict(set)
    files = list((lib / "results").glob("EMOGI_*/*.h5"))
    assert len(files) == 6
    for path in files:
        with h5py.File(path, "r") as f:
            names = [tuple(v) for v in f["gene_names"].asstr()[:]]
            dest = np.array([idx for idx, k in enumerate(names) if k in targets])
            for i in range(0, len(names), 512):
                # HDF5 rows are message sources and columns are recipients.
                block = f["network"][i : i + 512, :][:, dest]
                rr, cc = np.nonzero(block)
                for a, b in zip(rr + i, dest[cc]):
                    src, tgt = names[a], names[b]
                    if src != tgt and src in selected:
                        union[tgt].add(src)
                        if path.name == "CPDB_multiomics.h5":
                            cp[tgt].add(src)
    print("Independent HDF5 edge reconstruction complete", flush=True)
    return splits, labelled, union, cp


def weight(y, h, d, high):
    # Assign members one tied block at a time, independently within each outcome class.
    w = np.zeros(len(y))
    for c in [0, 1]:
        blocks = defaultdict(list)
        for j in np.flatnonzero((y == c) & (d >= 5)):
            blocks[h[j]].append(j)
        need = sum(map(len, blocks.values())) / 3
        for x in sorted(blocks, reverse=high):
            members = blocks[x]
            take = min(len(members), need)
            w[members] = take / len(members)
            need -= take
            if need <= 0:
                break
    return w


def ap(y, p, w):
    ranks = defaultdict(lambda: np.zeros(2))
    for a, b, c in zip(y, p, w):
        if c > 0:
            ranks[b][int(a)] += c
    total = tp = acc = 0
    for k in sorted(ranks, reverse=True):
        neg, pos = ranks[k]
        total += neg + pos
        tp += pos
        acc += pos * tp / total
    return acc / tp


def main():
    splits, labelled, union, cp = obtain()
    q = read("subgroup_runs")
    q = q[q.definition == "union5"].set_index(["repeat", "fold", "seed", "group"])
    a = read("perturbation_runs").set_index(["repeat", "fold", "seed"])
    n = 0
    for sp in splits:
        r, f = sp["repeat"], sp["fold"]
        train = set(map(tuple, sp["train"]))
        test = list(map(tuple, sp["test"]))
        y = np.array([labelled[k] for k in test])
        bygraph = {}
        for net, neighbours in [("cpdb", cp), ("union", union)]:
            tr = [train & neighbours[k] for k in test]
            d = np.array([len(v) for v in tr])
            p = np.array([mean(labelled[k] for k in v) if v else np.nan for v in tr])
            bygraph[net] = (d, p)
        h = np.where(y == 1, 1 - p, p)
        weights = {
            "high": weight(y, h, d, True),
            "low": weight(y, h, d, False),
            "eligible": (d >= 5) * 1.0,
        }
        for seed in (1, 2, 72):
            data = dict(np.load(base / "work" / f"r{r}_f{f}_seed{seed}.npz"))
            close(y, data["y"])
            for k, (di, pi) in bygraph.items():
                close(di, data[k + "_d"])
                close(pi, data[k + "_p"])
            for name in (
                "gate",
                "baseline",
                "attention",
                "native",
                "mean",
                "7001",
                "7002",
                "7003",
                "smooth",
            ):
                close(ap(y, data[name], np.ones(len(y))), a.loc[(r, f, seed), name + "_ap"])
                for group, w in weights.items():
                    close(ap(y, data[name], w), q.loc[(r, f, seed, group), name + "_ap"])
                    n += 1
    print("All ten partitions, six input matrices and 17,898 labels checked.")
    print(n, "weighted AP values, plus all 270 full-fold AP values verified.")
    for name in ("baseline", "mean", "attention", "shuffle", "smooth"):
        d = q[name + "_benefit"].unstack("group")
        diff = (d.high - d.low).groupby(level=[0, 1]).mean().tolist()
        m = mean(diff)
        se = sqrt(0.35) * stdev(diff)
        item = read("interactions")
        row = item[(item.ref == name) & (item.definition == "union5") & (item.metric == "ap")].iloc[
            0
        ]
        close(
            [m, m - t.ppf(0.975, 9) * se, m + t.ppf(0.975, 9) * se], [row.delta, row.low, row.high]
        )
    print("All five main subgroup interactions reproduced.")


if __name__ == "__main__":
    main()
