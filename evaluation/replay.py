"""Check locked files, replay tabulations and quantify exploratory top-20 overlap."""

import argparse
import csv
import json
import math
from pathlib import Path

from design import ROOT, MANIFEST, digest, protocol, require


def check(root=ROOT):
    folder = root / "splits_v1"
    master = folder / "manifest.json"
    require(digest(master) == MANIFEST, "changed manifest")
    seen = {1: set(), 2: set()}
    universe, unique, counts = None, set(), {}
    for meta in json.loads(master.read_bytes())["folds"]:
        name = meta["file"]
        path = folder / name
        require(digest(path) == meta["sha256"], name)
        fold = json.loads(path.read_bytes())
        train, val, test = [[tuple(x) for x in fold[k]] for k in ("train", "validation", "test")]
        keys = set(train + val + test)
        if universe is None:
            universe = keys
        r = fold["repeat"]
        require(keys == universe and len(keys) == len(train + val + test) == 8265, name)
        require(
            len(val) == 239 and len(test) in (596, 597) and not seen[r].intersection(test), name
        )
        seen[r].update(test)
        unique.add(frozenset(test))
        counts[name] = (len(train), len(test))
    require(seen[1] == seen[2] and len(seen[1]) == 2983 and len(unique) == 10, "CPDB coverage")
    plan = protocol("formal")
    require(
        plan == json.loads((root / "plan/protocol.json").read_bytes()), "changed code or protocol"
    )
    with (root / "plan/jobs.csv").open(newline="") as f:
        grid = list(csv.DictReader(f))
    require(grid == [{k: str(v) for k, v in j.items()} for j in plan["jobs"]], "changed job list")
    return [
        dict(j, n_train=counts[j["split"]][0], n_test=counts[j["split"]][1]) for j in plan["jobs"]
    ]


def read_runs(source, tasks):
    jobs = {t["key"]: t for t in tasks}
    rows = []
    for raw in source:
        job = jobs.pop(raw["key"], None)
        require(
            job
            and all(str(raw.get(k)) == str(v) for k, v in job.items())
            and raw["profile"] == "formal"
            and raw["part"] == "test",
            "job identity mismatch",
        )
        scores = {k: float(raw[k]) for k in ("ap", "auroc", "precision20")}
        hits = int(raw["hits20"])
        require(
            all(math.isfinite(x) and 0 <= x <= 1 for x in scores.values())
            and hits / 20 == scores["precision20"],
            "invalid metric",
        )
        rows.append(dict(job, hits20=hits, **scores))
    require(not jobs and len(rows) == 210, "incomplete grid")
    return rows


def turnover(a, b):
    """Return intersection, replacements, positives added/removed and net change, a vs b."""
    left, right = dict(a), dict(b)
    require(len(a) == len(b) == len(left) == len(right) == 20, "invalid shortlist")
    require(set(left.values()) | set(right.values()) <= {0, 1}, "invalid label")
    shared = left.keys() & right.keys()
    require(all(left[i] == right[i] for i in shared), "inconsistent label")
    added = sum(left[i] for i in left.keys() - shared)
    removed = sum(right[i] for i in right.keys() - shared)
    return len(shared), 20 - len(shared), added, removed, added - removed


def seed_pairs(lists):
    from itertools import combinations

    output = []
    for r, f, m in sorted({(r, f, m) for r, f, s, m in lists}):
        for a, b in combinations((72, 1, 2), 2):
            shared, changed, *_ = turnover(lists[r, f, a, m], lists[r, f, b, m])
            output.append(
                dict(
                    repeat=r, fold=f, method=m, seed_a=a, seed_b=b, shared=shared, replaced=changed
                )
            )
    return output


def extract(tasks, rows, base):
    import io
    import zipfile

    lists, cohorts = {}, {}
    hits = {r["key"]: r["hits20"] for r in rows}
    for t in tasks:
        key, name = t["key"], t["split"]
        with zipfile.ZipFile(base / (key + ".zip")) as z:
            data = list(csv.DictReader(io.StringIO(z.read("predictions.csv").decode())))
        ids = [(x["gene_id"], x["symbol"]) for x in data]
        expected = json.loads((ROOT / "splits_v1" / name).read_bytes())["test"]
        require(ids == list(map(tuple, expected)), key)
        y = [int(x["label"]) for x in data]
        require(cohorts.setdefault(name, y) == y and set(y) == {0, 1}, key)
        scores = [float(x["score"]) for x in data]
        require(all(0 <= x <= 1 for x in scores), key)
        order = sorted(range(len(data)), key=lambda i: -scores[i])
        require(scores[order[19]] > scores[order[20]], "boundary tie")
        top = [(ids[i], y[i]) for i in order[:20]]
        require(sum(v for _, v in top) == hits[key], key)
        lists[t["repeat"], t["fold"], t["seed"], t["method"]] = top
    output = []
    for (r, f, s, m), select in lists.items():
        if m != "gate":
            continue
        for ref in ("baseline", "emgnn"):
            values = turnover(select, lists[r, f, s, ref])
            item = dict(repeat=r, fold=f, seed=s, reference=ref)
            item.update(
                zip(("shared", "replaced", "positive_in", "positive_out", "delta_hits"), values)
            )
            output.append(item)
    return output, seed_pairs(lists)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="?", type=Path)
    parser.add_argument("--done", type=Path, help="optional verified local job archives")
    parser.add_argument("--out", type=Path, default=Path("replayed"))
    args = parser.parse_args()
    tasks = check()
    print("Verified 10 files, 2 x 2,983 test keys, 210 jobs and all code hashes.")
    if not args.runs:
        return
    from analysis import compare

    with args.runs.open(newline="") as f:
        rows = read_runs(csv.DictReader(f), tasks)
    tables = compare(rows)
    if args.done:
        tables["shortlists"], tables["seed_pairs"] = extract(tasks, rows, args.done)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, values in tables.items():
        with (args.out / (name + ".csv")).open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=values[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
    print("Wrote", len(tables), "tables to", args.out)


if __name__ == "__main__":
    main()
