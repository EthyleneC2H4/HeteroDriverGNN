"""Restore control weights on CPU and reproduce recorded test probabilities."""

import argparse, csv, io, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
import torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "controls"))
from control_protocol import EXPECTED, COUNTS, ARMS
import design, train
from control_models import build
from vault import atomic, inspect
from analysis import as_csv
from sync import check_report


def compare_probs(reference, new, labels):
    design.require(
        len(reference) == len(new) == len(labels)
        and all(np.isfinite(x).all() for x in (reference, new)),
        "invalid probabilities",
    )
    delta = np.abs(reference - new)
    design.require(np.max(delta) < 1.0e-4, "maximum absolute discrepancy above tolerance")
    return dict(
        n=len(labels),
        max_abs_error=float(np.max(delta)),
        mean_abs_error=float(np.mean(delta)),
        abs_ap_error=abs(
            average_precision_score(labels, reference) - average_precision_score(labels, new)
        ),
        identical_top20=set(np.argsort(-reference, kind="stable")[:20])
        == set(np.argsort(-new, kind="stable")[:20]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--profile", choices=["pilot", "formal"], default="formal")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    src = args.source / args.profile
    p = json.loads((src / "protocol.json").read_bytes())
    design.require(
        p["parent"] == EXPECTED
        and p["profile"] == args.profile
        and len(p["jobs"]) == (60 if args.profile == "formal" else 2),
        "wrong study",
    )
    check_report(src, p)
    part = "test" if args.profile == "formal" else "validation"
    torch.set_num_threads(3)
    splits, known = design.validate()
    info = train.load_graph("cpu", known)
    b = info["batch"]
    models = {}
    rows = []
    start = time.time()
    original_mapping = None
    for j in p["jobs"]:
        key = j["key"]
        arm = j["method"]
        meta, f = inspect((src / "done" / (key + ".zip")).read_bytes(), j, p["id"], True)
        if arm not in models:
            model = build(arm, p["settings"], info, "cpu")
            model.eval().requires_grad_(False)
            train.sparse_gcn(model)
            models[arm] = model
            original_mapping = model.input_to_meta.clone()
        model = models[arm]
        weights = torch.load(io.BytesIO(f["best.pt"]), weights_only=True, map_location="cpu")
        design.require(
            torch.equal(weights["input_to_meta"], original_mapping)
            and all(torch.isfinite(t).all() for t in weights.values()),
            "invalid state",
        )
        model.load_state_dict(weights, strict=True)
        idx = train.split_indices(info, splits[j["split"]], part, "cpu")
        recorded = list(csv.DictReader(io.StringIO(f["predictions.csv"].decode())))
        design.require(
            [[r["gene_id"], r["symbol"]] for r in recorded] == splits[j["split"]][part]
            and meta["part"] == part,
            "different prediction list",
        )
        labels = np.array([int(x["label"]) for x in recorded])
        design.require(np.array_equal(info["meta_y"][idx].numpy(), labels), "label alignment")
        actual = np.array([float(x["score"]) for x in recorded])
        with torch.no_grad():
            scores = model(b.x, b.edge_index, b)[len(b.x) :, 1][idx].exp().double().numpy()
        rows.append(dict(**j, part=part, **compare_probs(actual, scores, labels)))
        if len(rows) % 10 == 0:
            print("Restored", len(rows), round(time.time() - start, 1), "s", flush=True)
    atomic(args.out, as_csv(rows))
    print(
        "Restored all",
        len(rows),
        part,
        "classifiers. Number of probabilities",
        sum(r["n"] for r in rows),
    )
    print(
        "Largest discrepancies",
        max(r["max_abs_error"] for r in rows),
        max(r["abs_ap_error"] for r in rows),
        "same top-20 lists",
        sum(r["identical_top20"] for r in rows),
    )


if __name__ == "__main__":
    main()
