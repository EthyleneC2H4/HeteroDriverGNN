"""Recompute AP and paired statistics from the sealed per-record predictions."""

import csv
import io
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t
from sklearn.metrics import average_precision_score, roc_auc_score

from design import ARMS, SEEDS, encoded, protocol, require, sha, validate
from vault import atomic, inspect


def holm(values):
    p = np.asarray(values, dtype=float)
    require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), "invalid p-values")
    order = np.argsort(p)
    out = np.zeros_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out.tolist()


def paired(x, ratio):
    x = np.asarray(x, dtype=float)
    require(
        x.shape == (10,) and np.isfinite(x).all() and ratio > 0,
        "expected ten finite fold differences",
    )
    avg = float(x.mean())
    df = len(x) - 1
    se = math.sqrt((1 / len(x) + ratio) * x.var(ddof=1))
    # Constant differences cannot supply a variance estimate. No significance claim.
    if np.ptp(x) < 1e-14:
        return dict(
            delta=avg,
            df=df,
            se=0.0,
            ci_low=None,
            ci_high=None,
            p=1.0,
            note="degenerate variance; no inference",
        )
    half = t.ppf(0.975, df) * se
    return dict(
        delta=avg,
        se=se,
        df=df,
        ci_low=avg - half,
        ci_high=avg + half,
        p=float(2 * t.sf(abs(avg / se), df)),
        note="",
    )


def score(rows, expected, truth):
    order = [(v["gene_id"], v["symbol"]) for v in rows]
    require(order == list(map(tuple, expected)), "prediction cohort or order changed")
    y = np.array([int(v["label"]) for v in rows])
    require(np.array_equal(y, [truth[k] for k in order]) and set(y) == {0, 1}, "invalid labels")
    pred = np.array([float(v["score"]) for v in rows])
    require(
        len(pred) >= 20 and np.isfinite(pred).all() and (pred >= 0).all() and (pred <= 1).all(),
        "invalid scores",
    )
    ranked = np.argsort(-pred, kind="stable")
    hits = int(y[ranked[:20]].sum())
    return dict(
        ap=float(average_precision_score(y, pred)),
        auroc=float(roc_auc_score(y, pred)),
        hits20=hits,
        precision20=hits / 20,
        tied20=bool(len(y) > 20 and pred[ranked[19]] == pred[ranked[20]]),
    )


def compare(rows):
    lookup = {(r["repeat"], r["fold"], r["seed"], r["method"]): r for r in rows}
    coords = [(r, f) for r in (1, 2) for f in range(1, 6)]
    expected = {(r, f, s, m) for r, f in coords for s in SEEDS for m in ARMS}
    require(
        len(lookup) == len(rows) and set(lookup) == expected, "missing, extra or duplicate rows"
    )
    metrics = ["ap", "auroc", "precision20", "hits20"]

    def avg(rs, k):
        return float(np.mean([v[k] for v in rs]))

    folds = []
    repeats = []
    summary = []
    contrasts = []
    deltas = []
    ratios = []
    for r, f in coords:
        subset = [lookup[r, f, s, m] for s in SEEDS for m in ARMS]
        signatures = {(v["split_hash"], v["n_train"], v["n_test"]) for v in subset}
        require(len(signatures) == 1, "unpaired split hashes or sample counts")
        ratios.append(subset[0]["n_test"] / subset[0]["n_train"])
        for m in ARMS:
            rs = [lookup[r, f, s, m] for s in SEEDS]
            folds.append(
                dict(
                    repeat=r,
                    fold=f,
                    method=m,
                    split_hash=rs[0]["split_hash"],
                    **{k: avg(rs, k) for k in metrics},
                    seed_sd_ap=float(np.std([v["ap"] for v in rs], ddof=1)),
                )
            )
    require(len({v["split_hash"] for v in folds}) == 10, "duplicate splits")
    for m in ARMS:
        fs = [v for v in folds if v["method"] == m]
        for r in (1, 2):
            rs = [v for v in fs if v["repeat"] == r]
            repeats.append(dict(method=m, repeat=r, **{k: avg(rs, k) for k in metrics}))
        summary.append(
            dict(
                method=m,
                **{k: avg(fs, k) for k in metrics},
                sd_fold_ap=float(np.std([v["ap"] for v in fs], ddof=1)),
                mean_within_fold_sd=avg(fs, "seed_sd_ap"),
            )
        )
    for m, base in [(m, "baseline") for m in ARMS[1:6]] + [("gate", "emgnn")]:
        block = []
        for r, f in coords:
            obs = {
                k: float(np.mean([lookup[r, f, s, m][k] - lookup[r, f, s, base][k] for s in SEEDS]))
                for k in metrics
            }
            row = dict(repeat=r, fold=f, method=m, reference=base, **obs)
            block.append(row)
            deltas.append(row)
        x = np.array([v["ap"] for v in block])
        if base == "baseline":
            contrasts.append(
                dict(
                    method=m,
                    reference=base,
                    positive_folds=int((x > 0).sum()),
                    ratio=0.25,
                    **paired(x, 0.25),
                    delta_auroc=avg(block, "auroc"),
                    delta_hits20=avg(block, "hits20"),
                    delta_precision20=avg(block, "precision20"),
                )
            )
        else:
            published = [
                dict(
                    method=m,
                    reference=base,
                    positive_folds=int((x > 0).sum()),
                    **{f"delta_{k}": avg(block, k) for k in metrics},
                )
            ]

    def correct(rs):
        for row, adj in zip(rs, holm([v["p"] for v in rs])):
            row["p_holm"] = adj

    correct(contrasts)
    alt_ratio = float(np.mean(ratios))
    sensitivity = [
        dict(
            method=m,
            ratio=alt_ratio,
            **paired(
                [v["ap"] for v in deltas if v["method"] == m and v["reference"] == "baseline"],
                alt_ratio,
            ),
        )
        for m in ARMS[1:6]
    ]
    correct(sensitivity)
    return dict(
        summary=summary,
        folds=folds,
        repeats=repeats,
        contrasts=contrasts,
        fold_differences=deltas,
        gate_vs_emgnn=published,
        sensitivity=sensitivity,
    )


def as_csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def report(root):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_bytes())
    require(p == protocol(p["profile"]), "report protocol mismatch")
    expected = {j["key"] for j in p["jobs"]}
    actual = {f.stem for f in (root / "done").glob("*.zip")}
    require(
        expected == actual,
        f"missing {len(expected-actual)} runs, extra {len(actual-expected)} runs",
    )
    splits, known = validate()
    part = "test" if p["profile"] == "formal" else "validation"
    rows = []
    sources = {}
    for j in p["jobs"]:
        data = (root / "done" / (j["key"] + ".zip")).read_bytes()
        sources[j["key"]] = sha(data)
        meta, files = inspect(data, j, p["id"], True)
        s = splits[j["split"]]
        require(
            meta["part"] == part and meta["settings"] == p["settings"],
            "wrong profile or model settings",
        )
        require(
            meta["sizes"] == {k: len(s[k]) for k in ("train", "validation", "test")},
            "different split sizes",
        )
        require(
            meta["pretrained_tensors"] == (8 if j["method"] == "graphmae" else 0),
            "invalid encoder initialization",
        )
        preds = list(csv.DictReader(io.StringIO(files["predictions.csv"].decode())))
        metrics = score(preds, s[part], known)
        rows.append(
            dict(
                **j,
                profile=p["profile"],
                part=part,
                n_train=len(s["train"]),
                n_test=len(s["test"]),
                **metrics,
                best_epoch=meta["best_epoch"],
                epochs=meta["epochs"],
                parameters=meta["parameters"],
                seconds=meta["elapsed_seconds"],
                peak_bytes=meta["peak_bytes"],
                accelerator=meta["env"]["accelerator"],
            )
        )
    tables = {"runs": rows}
    if part == "test":
        tables.update(compare(rows))
    else:
        factors = [
            r["seconds"]
            / (r["epochs"] + (p["settings"]["pretrain_epochs"] if r["method"] == "graphmae" else 0))
            for r in rows
        ]
        if p["profile"] == "pilot":
            tables["timing_scenarios"] = [
                dict(
                    assumed_supervised_epochs=n,
                    approx_gpu_hours=30 * (sum(factors) * n + factors[4] * 200) / 3600,
                )
                for n in (300, 600, 1000, 2000)
            ]
    path = root / "report"
    contents = {k + ".csv": as_csv(rs) for k, rs in tables.items()}
    if part == "test":
        from plots import forest

        contents.update(forest(tables))
    for name, b in contents.items():
        atomic(path / name, b)
    atomic(
        path / "audit.json",
        encoded(
            dict(
                protocol=p["id"],
                profile=p["profile"],
                part=part,
                sources=sources,
                reports={k: sha(v) for k, v in contents.items()},
            )
        ),
    )
    print("Wrote", path, "|", len(rows), part, "runs", flush=True)
