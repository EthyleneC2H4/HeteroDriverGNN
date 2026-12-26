"""Derive and export secondary analyses after all control runs have been sealed."""

import argparse, csv, io, json, hashlib, sys, zipfile, shutil
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "controls"))
import paired_controls as compare
from control_protocol import COUNTS, EXPECTED
from analysis import as_csv, score
from design import require, encoded, sha, validate
from sync import check_report
from vault import inspect, atomic


def group_job(cache, new, y, idx):
    require(
        np.array_equal(cache["test"], idx) and np.array_equal(cache["y"], y),
        "test ordering or labels",
    )
    h = np.where(y == 1, 1 - cache["union_p"], cache["union_p"])
    lo, hi = compare.tail_weights(y, cache["union_d"], h)
    result = {}
    for k, w in [("low", lo), ("high", hi)]:
        for label, p in [("gate", cache["gate"]), ("control", new)]:
            result[f"{k}_{label}"] = float(average_precision_score(y, p, sample_weight=w))
    return result


def static_stats(arr):
    result = []
    for i in range(3):
        k = f"hl_gates.{i}.logits"
        require(k in arr and arr[k].shape == (64,), "wrong coefficient shape")
        v = expit(np.asarray(arr[k], dtype=float))
        require(np.isfinite(v).all(), "gate invalid")
        result.append(
            dict(
                layer=i + 1,
                mean_g=v.mean(),
                sd_g=v.std(ddof=1),
                min_g=v.min(),
                max_g=v.max(),
                fraction_at_or_below_half=float((v <= 0.5).mean()),
            )
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--study", type=Path, required=True)
    args = ap.parse_args()
    src = args.source.resolve() / "formal"
    control = args.study.resolve() / "controls"
    g = root / "controls/audit/private"
    parent = root / "evaluation/runs/formal"
    p = json.loads((src / "protocol.json").read_bytes())
    require(
        p == json.loads((control / "plan/formal/protocol.json").read_bytes())
        and p["parent"] == EXPECTED
        and p["profile"] == "formal",
        "protocol",
    )
    require(p["id"] == sha(encoded({k: v for k, v in p.items() if k != "id"})), "id")
    check_report(src, p)
    parent_plan = json.loads((parent / "protocol.json").read_bytes())
    require(parent_plan["id"] == EXPECTED, "parent")
    check_report(parent, parent_plan)
    require(len(p["jobs"]) == 60 and len(list((src / "done").glob("*.zip"))) == 60, "not all tasks")
    splits, truth = validate()
    parent_rows = compare.read(parent / "report/runs.csv")
    added = compare.read(src / "report/runs.csv")
    old = {r["key"]: r for r in parent_rows}
    now = {r["key"]: r for r in added}
    # Reconstruct original exact meta-key index order without relying on scores.
    import h5py

    keys = {}
    for name in splits["r1_f1.json"]["dataset_names"]:
        files = list((root / "evaluation/results").glob("*/" + name + "*_multiomics.h5"))
        if name == "IREF":
            files = [f for f in files if f.name == "IREF_multiomics.h5"]
        require(len(files) == 1, name)
        with h5py.File(files[0]) as f:
            for key in map(tuple, f["gene_names"].asstr()[:]):
                keys.setdefault(key, len(keys))
    require(len(keys) == 22659, "meta-key count")
    rows = []
    coeff = []
    hardware = {}
    contrast = compare.compute(parent_rows, added)
    for j in p["jobs"]:
        k = j["key"]
        m = j["method"]
        seed = j["seed"]
        fold = j["fold"]
        repeat = j["repeat"]
        meta, files = inspect((src / "done" / (k + ".zip")).read_bytes(), j, p["id"], True)
        require(meta["part"] == "test" and meta["parameters"] == COUNTS[m], "wrong arm")
        hardware[k] = meta["env"]
        preds = list(csv.DictReader(io.StringIO(files["predictions.csv"].decode())))
        test = splits[j["split"]]["test"]
        metrics = score(preds, test, truth)
        for col in ["ap", "auroc", "hits20", "precision20"]:
            require(abs(metrics[col] - float(now[k][col])) < 1e-11, "bad score")
        expected = f"r{repeat}_f{fold}_seed{seed}"
        gate = old[expected + "_gate"]
        require(j["split_hash"] == gate["split_hash"], "different partitions")
        cached = np.load(g / "membership" / (expected + ".npz"))
        y = np.asarray([int(v["label"]) for v in preds])
        require(
            abs(average_precision_score(y, cached["gate"]) - float(gate["ap"])) < 1e-11, "cached AP"
        )
        pred = np.asarray([float(v["score"]) for v in preds])
        rows.append(dict(**j, **group_job(cached, pred, y, [keys[tuple(h)] for h in test])))
        state = torch.load(io.BytesIO(files["best.pt"]), map_location="cpu", weights_only=True)
        if m == "static":
            require(not any("affine" in key for key in state), "static weight shape")
            coeff.extend(
                dict(key=k, repeat=repeat, fold=fold, seed=seed, **record)
                for record in static_stats(state)
            )
        else:
            require(
                all(state[f"hl_gates.{i}.affine.weight"].shape == (64, 128) for i in range(3)),
                "invalid matched weights",
            )
    require(len(coeff) == 90, "bad static results")
    require(len({str(sorted(v.items())) for v in hardware.values()}) == 1, "mixed hardware")
    contrast.update(
        control_groups=rows,
        control_interactions=compare.group_contrasts(rows),
        static_coefficients=coeff,
    )
    path = root / "controls/audit/results"
    for name, records in contrast.items():
        atomic(path / (name + ".csv"), as_csv(records))
    atomic(path / "control_runs.csv", (src / "report/runs.csv").read_bytes())
    atomic(path / "environment.json", encoded(next(iter(hardware.values()))))
    print(
        "Verified archived parent and two complete controls with a single backend. Exported",
        len(contrast) + 1,
        "CSV tables.",
    )


if __name__ == "__main__":
    main()
