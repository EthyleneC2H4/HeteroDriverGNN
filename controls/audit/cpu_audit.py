"""Internal CPU check of all nine architectures. OpenAI Codex assisted with implementation. No refitting, reselection or score replacement."""

from pathlib import Path
import csv, io, json, sys, hashlib, gc
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

PARENT = "d78e1c58721ecbae570bf24b6b7f688337184288c3986f98b1fdd501dc776814"
CONTROL = "eac466603a2814555bf57882c80fffbd87a061da39da39abe6f3044b86245adf"


def replay(study, archives, control_archives, dest):
    sys.path.insert(0, str(study.resolve()))
    sys.path.insert(0, str(study.resolve().parent / "controls"))
    import train, design
    import control_protocol, control_models
    from vault import inspect, atomic
    from design import require

    torch.set_num_threads(2)
    frozen = design.protocol("formal")
    require(frozen["id"] == PARENT and len(frozen["jobs"]) == 210, "parent checksum")
    require(
        frozen == json.loads((archives / "protocol.json").read_bytes()),
        "parent protocol changed",
    )
    src = json.loads((archives / "report/audit.json").read_bytes())["sources"]
    require(len(src) == 210, "number of inputs")
    splits, known = design.validate()
    info = train.load_graph("cpu", known)
    b = info["batch"]
    rows = []
    additional = control_protocol.make("formal")
    require(
        additional["id"] == CONTROL and len(additional["jobs"]) == 60,
        "control checksum",
    )
    require(
        additional == json.loads((control_archives / "protocol.json").read_bytes()),
        "control protocol changed",
    )
    for variant, folder, factory in [
        (additional, control_archives, control_models.build),
        (frozen, archives, train.network),
    ]:
        src = json.loads((folder / "report/audit.json").read_bytes())["sources"]
        require(len(src) == len(variant["jobs"]), "input count")
        for name in dict.fromkeys(j["method"] for j in variant["jobs"]):
            model = (
                factory(name, variant["settings"], info, "cpu")
                .eval()
                .requires_grad_(False)
            )
            train.sparse_gcn(model)
            keys = [j for j in variant["jobs"] if j["method"] == name]
            require(len(keys) == 30, name)
            for j in keys:
                raw = (folder / "done" / (j["key"] + ".zip")).read_bytes()
                require(
                    hashlib.sha256(raw).hexdigest() == src[j["key"]], "archive digest"
                )
                meta, files = inspect(raw, j, variant["id"], True)
                values = torch.load(
                    io.BytesIO(files["best.pt"]), map_location="cpu", weights_only=True
                )
                require(
                    all(torch.isfinite(v).all().item() for v in values.values()),
                    "non-finite weights",
                )
                if "input_to_meta" in values:
                    require(
                        torch.equal(values["input_to_meta"], model.input_to_meta),
                        "meta assignments",
                    )
                model.load_state_dict(values, strict=True)
                split = splits[j["split"]]
                idx = train.split_indices(info, split, "test", "cpu")
                rec = list(
                    csv.DictReader(io.StringIO(files["predictions.csv"].decode()))
                )
                require(
                    meta["part"] == "test"
                    and [[v["gene_id"], v["symbol"]] for v in rec] == split["test"],
                    "stored order",
                )
                y = np.asarray([int(x["label"]) for x in rec])
                require(np.array_equal(y, info["meta_y"][idx].numpy()), "stored labels")
                with torch.no_grad():
                    got = (
                        model(b.x, b.edge_index, b)[len(b.x) :, 1][idx]
                        .exp()
                        .double()
                        .numpy()
                    )
                truth = np.asarray([float(x["score"]) for x in rec])
                diff = np.abs(truth - got)
                require(
                    np.isfinite(diff).all()
                    and len(y) == len(got)
                    and np.all((0 <= got) & (got <= 1)),
                    "probabilities",
                )
                order1 = np.argsort(-truth, kind="stable")[:20]
                order2 = np.argsort(-got, kind="stable")[:20]
                rows.append(
                    dict(
                        method=name,
                        key=j["key"],
                        fold=j["fold"],
                        repeat=j["repeat"],
                        seed=j["seed"],
                        n=len(y),
                        archive_ap=average_precision_score(y, truth),
                        cpu_ap=average_precision_score(y, got),
                        max_abs_error=diff.max(),
                        mean_abs_error=diff.mean(),
                        abs_ap_error=abs(
                            average_precision_score(y, truth)
                            - average_precision_score(y, got)
                        ),
                        abs_auroc_error=abs(
                            roc_auc_score(y, truth) - roc_auc_score(y, got)
                        ),
                        identical_top20=set(order1) == set(order2),
                        different_hits=int(y[order2].sum()) - int(y[order1].sum()),
                    )
                )
            del model
            gc.collect()
            frame = pd.DataFrame(rows[-30:])
            print(
                name,
                len(rows),
                frame.max_abs_error.max(),
                frame.abs_ap_error.max(),
                frame.identical_top20.sum(),
                flush=True,
            )
    frame = pd.DataFrame(rows)
    require(
        len(frame) == 270 and frame.key.is_unique and frame.n.sum() == 161082,
        "coverage",
    )
    require(frame.max_abs_error.max() < 1e-4, "replay exceeds tolerance")
    sensitivity = []
    from scipy.stats import t
    from statsmodels.stats.multitest import multipletests

    byfold = frame.groupby(["repeat", "fold", "method"])[
        ["archive_ap", "cpu_ap"]
    ].mean()
    for outcome in ("archive_ap", "cpu_ap"):
        values = byfold[outcome].unstack("method")
        for axis, comps in [
            ("baseline", ["gate", "attention", "dropedge", "graphmae", "focal"]),
            ("gate", ["matched", "static"]),
            (
                "gate",
                ["attention", "dropedge", "graphmae", "focal", "matched", "static"],
            ),
        ]:
            diffs = values[comps].sub(values[axis], axis=0)
            if axis == "gate":
                diffs = -diffs
            se = diffs.std(ddof=1) * np.sqrt(0.35)
            raw_p = 2 * t.sf(abs(diffs.mean() / se), 9)
            adj = multipletests(raw_p, method="holm")[1]
            for i, k in enumerate(comps):
                sensitivity.append(
                    dict(
                        scores=outcome,
                        family=len(comps),
                        first="gate" if axis == "gate" else k,
                        second=k if axis == "gate" else axis,
                        delta=diffs[k].mean(),
                        n_positive=(diffs[k] > 0).sum(),
                        p=raw_p[i],
                        p_holm=adj[i],
                    )
                )
    tests = pd.DataFrame(sensitivity)
    index = ["family", "first", "second"]
    ref = tests[tests.scores == "archive_ap"].set_index(index)
    test = tests[tests.scores == "cpu_ap"].set_index(index)
    print(
        tests[tests.second.isin(["matched", "static"])].to_string(index=False),
        flush=True,
    )
    print(
        "Largest mean difference shift:",
        (ref.delta - test.delta).abs().max(),
        "largest Holm shift:",
        (ref.p_holm - test.p_holm).abs().max(),
        "changed decisions at 0.05:",
        ((ref.p_holm < 0.05) != (test.p_holm < 0.05)).sum(),
        flush=True,
    )
    atomic(dest, frame.to_csv(index=False).encode())
    atomic(dest.with_name("cpu_comparisons.csv"), tests.to_csv(index=False).encode())
    print(
        "Checks complete.",
        int(frame.n.sum()),
        "predictions.",
        frame.identical_top20.sum(),
        "unchanged top-20 sets.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "archives", "control_archives", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    replay(a.study, a.archives, a.control_archives, a.dest)
