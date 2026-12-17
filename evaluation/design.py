"""Immutable job grid and input validation for the two CPDB repetitions."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = "9948d6e88bd48d3b78a4d7ab5c464171e28491940bbe457eed1f5403263af7f1"
ARMS = ("baseline", "gate", "attention", "dropedge", "graphmae", "focal", "emgnn")
SEEDS = (72, 1, 2)


def require(value, message):
    if not value:
        raise ValueError(str(message))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encoded(o):
    return (
        json.dumps(o, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


def digest(file):
    return sha(file.read_bytes())


def validate(base=ROOT):
    from collections import defaultdict

    import h5py

    dest = base / "splits_v1"
    f = dest / "manifest.json"
    require(digest(f) == MANIFEST, "Input manifest changed")
    master = json.loads(f.read_bytes())
    # Rebuild connected components from all network records, including unlabelled bridges.
    parent = {}
    fields = {}
    known = {}
    cp = set()

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for line in master["hashes_hdf5"]:
        h, path = line.split("  ", 1)
        file = base / path
        require(digest(file) == h, path)
        with h5py.File(file) as data:
            names = data["gene_names"].asstr()[:]
            labels = sum(
                data["y_" + k][:].reshape(-1).astype(int) for k in ("train", "val", "test")
            )
            masks = sum(
                data["mask_" + k][:].reshape(-1).astype(int) for k in ("train", "val", "test")
            )
            require(masks.max() == 1 and (labels <= masks).all(), path)
        for (a, b), m, y in zip(names, masks, labels):
            key = (a, b)
            parent.setdefault(key, key)
            for i, s in enumerate((a.split(".")[0], b)):
                s = s.strip().upper()
                if s in {"", "NA", "NAN", "NONE", "NULL", "-"}:
                    continue
                x, z = sorted((find(key), find(fields.setdefault((i, s), key))))
                parent[z] = x
            if m:
                require(known.setdefault(key, int(y)) == y, "label conflict")
                if file.name == "CPDB_multiomics.h5":
                    cp.add(key)
    groups = defaultdict(set)
    for k in known:
        groups[find(k)].add(k)
    selected = set()
    for v in groups.values():
        require(len({known[k] for k in v}) == 1 and len(v & cp) <= 1, "ambiguous component")
        selected.add(min(v & cp or v))
    require(
        len(cp) == 2983 and len(selected) == 8265 and sum(known[k] for k in cp) == 796,
        "cohort mismatch",
    )
    tests = {1: set(), 2: set()}
    seen = set()
    splits = {}
    for r in master["folds"]:
        file = dest / r["file"]
        require(digest(file) == r["sha256"], file)
        d = json.loads(file.read_bytes())
        require(
            d["dataset_names"] == master["dataset_names"]
            and all(d[k] == r[k] for k in ("repeat", "fold")),
            file,
        )
        keys = [tuple(x) for part in ("train", "validation", "test") for x in d[part]]
        require(
            len(keys) == len(selected) and set(keys) == selected, "incomplete or duplicate group"
        )
        test = frozenset(map(tuple, d["test"]))
        require(
            test <= cp
            and set(map(tuple, d["validation"])) <= cp
            and test not in seen
            and not test & tests[d["repeat"]],
            file,
        )
        for part in ("train", "validation", "test"):
            require({known[tuple(k)] for k in d[part]} == {0, 1}, part)
        seen.add(test)
        tests[d["repeat"]].update(test)
        splits[r["file"]] = d
    require(len(seen) == 10 and tests[1] == tests[2] == cp, "incomplete CPDB coverage")
    return splits, known


def protocol(profile):
    require(profile in ("formal", "pilot", "check"), "bad profile")
    m = ROOT / "splits_v1/manifest.json"
    require(digest(m) == MANIFEST, "manifest hash")
    folds = json.loads(m.read_bytes())["folds"]
    epochs, pre, width, patience = {
        "formal": (2000, 200, 64, 250),
        "pilot": (8, 4, 64, 8),
        "check": (1, 1, 8, 1),
    }[profile]
    config = dict(
        epochs=epochs,
        pretrain_epochs=pre,
        hidden=width,
        patience=patience,
        lr=0.005,
        weight_decay=0.0005,
        n_layers=3,
        dropout=0.5,
        alpha=0.2,
        label_smoothing=0.05,
        dropedge=0.1,
        gamma=2.0,
        focal_alpha=0.75,
        mae_lr=0.001,
        mae_weight_decay=1e-5,
        mae_mask=0.5,
        grad_clip=1.0,
        eta_min=0.00001,
        reference="EMGNN-GCN constant LR, NLL, no clipping",
        selection="min validation NLL",
    )
    jobs = []
    for s in (folds if profile == "formal" else folds[:1]):
        for seed in (SEEDS if profile == "formal" else SEEDS[:1]):
            for arm in ARMS:
                jobs.append(
                    dict(
                        key=f"{s['file'][:-5]}_seed{seed}_{arm}",
                        method=arm,
                        seed=seed,
                        repeat=s["repeat"],
                        fold=s["fold"],
                        split=s["file"],
                        split_hash=s["sha256"],
                    )
                )
    files = [
        ROOT / "train.py",
        ROOT / "design.py",
        ROOT / "vault.py",
        ROOT / "reference/model.py",
        ROOT / "analysis.py",
        ROOT / "study.py",
        ROOT / "plots.py",
    ]
    for name in ["src", "benchmark"]:
        files.extend(sorted((ROOT / name).rglob("*.py")))
    p = dict(
        format=1,
        profile=profile,
        settings=config,
        manifest=MANIFEST,
        code={str(f.relative_to(ROOT)): digest(f) for f in files},
        jobs=jobs,
    )
    return dict(p, id=sha(encoded(p)))
