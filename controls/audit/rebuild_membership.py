"""Recover disagreement strata directly from six verified matrices and stored test assignments."""

import csv, json, sys, io
from pathlib import Path
from collections import defaultdict
import numpy as np
import h5py

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "controls"))
from control_protocol import EVAL, EXPECTED
from design import validate, require
from sync import check_report
from vault import inspect


def group_data(sp, source, truth, idx):
    tests = list(map(tuple, sp["test"]))
    tr = set(map(tuple, sp["train"]))
    va = set(map(tuple, sp["validation"]))
    require(not (tr & va or set(tests) & tr or set(tests) & va), "not disjoint")
    d = []
    ratio = []
    for k in tests:
        subset = source[k] & tr
        d.append(len(subset))
        ratio.append(sum(truth[s] for s in subset) / len(subset) if subset else np.nan)
    return dict(
        test=np.array([idx[x] for x in tests]),
        union_d=np.asarray(d),
        union_p=np.asarray(ratio),
        y=np.asarray([truth[x] for x in tests]),
    )


def rebuild():
    folds, truth = validate()
    original = root / "evaluation/runs/formal"
    plan = json.loads((original / "protocol.json").read_bytes())
    require(plan["id"] == EXPECTED, "parent id")
    check_report(original, plan)
    sample = folds["r1_f1.json"]
    participants = {tuple(v) for part in ("train", "test", "validation") for v in sample[part]}
    cp = {tuple(v) for x in folds.values() for v in x["test"]}
    require(len(cp) == 2983 and len(participants) == 8265, "coverage")
    network = defaultdict(set)
    idx = {}
    for name in sample["dataset_names"]:
        file = next(
            (EVAL / "results").glob(
                "*/" + ("STRINGdb" if name == "STRING" else name) + "_multiomics.h5"
            )
        )
        with h5py.File(file) as h:
            keys = list(map(tuple, h["gene_names"].asstr()[:]))
            for k in keys:
                idx.setdefault(k, len(idx))
            targets = np.array([i for i, k in enumerate(keys) if k in cp])
            # Read rows in bounded blocks. Exclude all sources outside the representatives.
            for i in range(0, len(keys), 512):
                rr, cc = np.nonzero(h["network"][i : i + 512, :][:, targets])
                for source, target in zip(rr + i, targets[cc]):
                    k, v = keys[source], keys[target]
                    if k in participants and k != v:
                        network[v].add(k)
    require(len(idx) == 22659, "meta order")
    out = root / "controls/audit/private/membership"
    out.mkdir(exist_ok=True, parents=True)
    eligible = positive = checked = 0
    for name, sp in folds.items():
        data = group_data(sp, network, truth, idx)
        eligible += int((data["union_d"] >= 5).sum())
        positive += int(data["y"][data["union_d"] >= 5].sum())
        for j in plan["jobs"]:
            if j["method"] != "gate" or j["split"] != name:
                continue
            key = j["key"]
            prefix = key.removesuffix("_gate")
            meta, files = inspect(
                (original / "done" / (key + ".zip")).read_bytes(), j, plan["id"], True
            )
            rows = list(csv.DictReader(io.StringIO(files["predictions.csv"].decode())))
            require([[v["gene_id"], v["symbol"]] for v in rows] == sp["test"], "order")
            require(np.array_equal(data["y"], [int(v["label"]) for v in rows]), "labels")
            data["gate"] = np.array([float(v["score"]) for v in rows])
            hist = root / "evaluation/diagnostics/work" / (prefix + ".npz")
            if hist.exists():
                with np.load(hist) as prior:
                    for label, v in data.items():
                        require(
                            np.array_equal(prior[label], v, equal_nan=True), f"{prefix}, {label}"
                        )
                checked += 1
            np.savez_compressed(out / (prefix + ".npz"), **data)
    print(
        "Six HDF5 inputs, ten folds, 30 original gate vectors. Exact matches to prior local archive:",
        checked,
    )
    require(eligible == 5317 and positive == 1578, "subgroup sizes")
    print(
        "Eligible across two repeats:",
        eligible,
        "of 5966, including",
        positive,
        "positive occurrences.",
    )


if __name__ == "__main__":
    rebuild()
