"""Run CPU-only interventions on the 30 fixed test checkpoints. Work arrays stay local."""

import csv, hashlib, io, json, sys, time, zipfile
import numpy as np
import torch
import pandas as pd
from sklearn.metrics import average_precision_score
from auditlib import (
    root,
    check,
    graph,
    training_neighbours,
    shuffled_nodes,
    replace_gate,
    checked_scores,
    folds,
    seeds,
)

study = root.parent
source = root.parent / "runs/formal"
sys.path.insert(0, str(study))
import design, train

torch.set_num_threads(3)
start = time.monotonic()


def log(*args):
    print(round(time.monotonic() - start, 1), *args, flush=True)


def open_job(key, audit, expected, y, weights=False):
    raw = (source / "done" / (key + ".zip")).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == audit["sources"][key], key)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        meta = json.loads(z.read("meta.json"))
        check(
            meta["part"] == "test"
            and meta["job"]["key"] == key
            and meta["protocol"] == audit["protocol"],
            key,
        )
        rows = list(csv.DictReader(io.StringIO(z.read("predictions.csv").decode())))
        check(
            [[x["gene_id"], x["symbol"]] for x in rows] == expected
            and np.array_equal(y, [int(x["label"]) for x in rows]),
            key,
        )
        weights = (
            torch.load(io.BytesIO(z.read("best.pt")), map_location="cpu", weights_only=True)
            if weights
            else None
        )
    return np.array([float(x["score"]) for x in rows]), weights


def prepare(model, b, info, splits):
    idx = model.input_to_meta.numpy().copy()
    edges = b.edge_index.numpy()
    layer = b.batch.numpy()
    n = len(info["node2idx"])
    check(info["dataset_names"][-1] == "CPDB" and np.unique(layer).size == 6, "network order")
    g = graph(edges, idx, n)
    cp = graph(edges[:, layer[edges[1]] == 5], idx, n)
    original = np.bincount(edges[1, edges[0] != edges[1]], minlength=len(idx))
    permutations = {
        str(k): torch.as_tensor(shuffled_nodes(layer, original, k)) for k in [7001, 7002, 7003]
    }
    log(
        "Unique directed nonself edges",
        g.nnz,
        cp.nnz,
        "CPDB. Reassigned fractions",
        [round(float((p.numpy() != np.arange(len(idx))).mean()), 4) for p in permutations.values()],
    )
    neighbours = {}
    for r, f in folds:
        split = splits[f"r{r}_f{f}.json"]
        test, tr = [train.split_indices(info, split, p, "cpu").numpy() for p in ("test", "train")]
        arr = {"test": test}
        for k, adj in [("union", g), ("cpdb", cp)]:
            d, p = training_neighbours(adj, test, tr, info["meta_y"].numpy())
            arr[k + "_d"], arr[k + "_p"] = d, p
        neighbours[r, f] = arr
    return idx, permutations, neighbours


def run():
    for directory in ("work", "tables"):
        (root / directory).mkdir(exist_ok=True)
    check(
        design.protocol("formal") == json.loads((source / "protocol.json").read_bytes()),
        "protocol changed",
    )
    audit = json.loads((source / "report/audit.json").read_bytes())
    plan = design.protocol("formal")
    check(
        plan["id"]
        == audit["protocol"]
        == "d78e1c58721ecbae570bf24b6b7f688337184288c3986f98b1fdd501dc776814",
        "wrong protocol",
    )
    splits, known = design.validate()
    log("Input digests and representative assignments verified")
    info = train.load_graph("cpu", known)
    b = info["batch"]
    n = len(b.x)
    model = train.network("gate", plan["settings"], info, "cpu")
    model.eval().requires_grad_(False)
    train.sparse_gcn(model)
    idx, perms, neighbours = prepare(model, b, info, splits)
    unmodified = {}
    mode = "native"

    def hook(i):
        def replace(module, x, g):
            if mode == "native":
                unmodified[i] = g.detach()
                return None
            return replace_gate(
                unmodified[i], b.batch, "shuffle" if mode in perms else mode, perms.get(mode)
            )

        return replace

    handles = [block.gate.register_forward_hook(hook(i)) for i, block in enumerate(model.hl_gates)]
    counts = np.bincount(idx, minlength=len(info["node2idx"]))
    check((counts > 0).all() and len(handles) == 3, "meta node mapping")
    results = []
    for r, f in folds:
        split = splits[f"r{r}_f{f}.json"]
        current = neighbours[r, f]
        target = current["test"]
        y = info["meta_y"].numpy()[target]
        for seed in seeds:
            key = f"r{r}_f{f}_seed{seed}"
            original, w = open_job(key + "_gate", audit, split["test"], y, True)
            baseline, _ = open_job(key + "_baseline", audit, split["test"], y)
            attention, _ = open_job(key + "_attention", audit, split["test"], y)
            check(np.array_equal(w["input_to_meta"].numpy(), idx), "mapping")
            model.load_state_dict(w, strict=True)
            predictions = {}
            unmodified.clear()
            with torch.no_grad():
                for mode in ("native", "mean", *perms, "smooth"):
                    out = model(b.x, b.edge_index, b)[n:, 1]
                    p = out[target].exp().double().numpy()
                    check(np.isfinite(p).all() and len(unmodified) == 3, "incomplete gate hook")
                    predictions[mode] = p
                    if mode == "native":
                        err = checked_scores(p, original)
                        log(key, "max probability discrepancy", f"{err:.3g}")
            residual = []
            for i in range(3):
                vals = (1 - unmodified[i]).mean(dim=1).numpy()
                residual.append((np.bincount(idx, weights=vals) / counts)[target])
            scores = np.stack(residual, axis=1)
            np.savez_compressed(
                root / "work" / (key + ".npz"),
                y=y,
                gate=original,
                baseline=baseline,
                attention=attention,
                residual=scores,
                **predictions,
                **current,
            )
            results.append(
                dict(
                    repeat=r,
                    fold=f,
                    seed=seed,
                    n=len(y),
                    max_abs_error=err,
                    abs_ap_error=abs(
                        average_precision_score(y, predictions["native"])
                        - average_precision_score(y, original)
                    ),
                    **{k: average_precision_score(y, q) for k, q in predictions.items()},
                )
            )
            pd.DataFrame(results).to_csv(root / "tables/replay.csv", index=False)
    check(len(results) == 30, "missing jobs")
    log(
        "Complete",
        len(results),
        "jobs,",
        sum(x["n"] for x in results),
        "original probabilities,",
        len(results) * 6,
        "full graph passes.",
    )
    for h in handles:
        h.remove()


if __name__ == "__main__":
    run()
