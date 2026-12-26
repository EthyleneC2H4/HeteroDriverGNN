"""Verify sealed outputs without importing the training engine or sklearn."""

from pathlib import Path
import csv, json, zipfile, hashlib, io, math, itertools, statistics, sys
from collections import defaultdict
import numpy as np
from scipy.stats import t, rankdata
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
controls = ["matched", "static"]
seeds = (72, 1, 2)
folds = list(itertools.product([1, 2], range(1, 6)))


def ensure(ok, msg="mismatch"):
    if not ok:
        raise ValueError(str(msg))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bundle(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        files = {n: z.read(n) for n in z.namelist()}
        ensure(z.testzip() is None and len(files) == len(z.namelist()), "unexpected ZIP")
    hashes = json.loads(files.pop("SHA256.json"))
    ensure(hashes == {k: sha(v) for k, v in files.items()}, "bundle hashes")
    ensure(set(files) == {"meta.json", "best.pt", "history.csv", "predictions.csv"}, "file set")
    return files


def closed_grid(records):
    ensure(
        len(records) == 60
        and set(records) == {(m, r, f, s) for m in controls for r, f in folds for s in seeds},
        "missing or duplicate jobs",
    )


def measures(y, s):
    s = np.asarray(s)
    y = np.asarray(y)
    ensure(
        np.all(np.isfinite(s)) and np.min(s) >= 0 and np.max(s) <= 1 and set(y) == {0, 1}, "values"
    )
    order = np.argsort(-s, kind="stable")
    ordered = s[order]
    ends = np.flatnonzero(np.r_[np.diff(ordered) != 0, True])
    tp = np.cumsum(y[order])[ends]
    ap = np.dot(np.diff(np.r_[0, tp]), tp / (ends + 1)) / tp[-1]
    pos = y.sum()
    auc = (rankdata(s)[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos))
    return ap, auc, int(y[order[:20]].sum())


def weighted_ap(y, s, w):
    counts = defaultdict(lambda: np.zeros(2))
    for label, score, weight in zip(y, s, w):
        if weight > 0:
            counts[score][int(label)] += weight
    area = N = tp = 0
    for value in sorted(counts, reverse=True):
        neg, pos = counts[value]
        N += neg + pos
        tp += pos
        area += pos * tp / N
    return area / tp


def checked_history(records, meta, max_epochs=2000, patience=250):
    ensure(1 <= len(records) == meta["epochs"] <= max_epochs, "history count")
    best = float("inf")
    epoch = 0
    for n, j in enumerate(records, 1):
        ensure(j["phase"] == "fit" and int(j["epoch"]) == n, "epoch/phase")
        v = float(j["val_nll"])
        ensure(math.isfinite(v) and math.isfinite(float(j["loss"])), "nonfinite")
        if v < best:
            best = v
            epoch = n
        if n - epoch == patience:
            ensure(n == len(records), "trained past early stop")
    ensure(len(records) == max_epochs or n - epoch == patience, "premature stop")
    ensure(meta["best_epoch"] == epoch and best == meta["val_nll"], "selection")


def equal(a, b):
    ensure(math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-11), (a, b))


def table(data):
    return list(csv.DictReader(io.StringIO(data.decode())))


def read(path):
    return table(path.read_bytes())


def verify_tests(report, source, ratio=0.25):
    rows = read(report)
    ps = []
    for row in rows:
        m = row["control"]
        a = [statistics.mean(source(m, r, f, s) for s in seeds) for r, f in folds]
        mean = statistics.mean(a)
        se = statistics.stdev(a) * math.sqrt(0.1 + ratio)
        lo, hi = t.interval(0.95, 9, loc=mean, scale=se)
        prob = 2 * t.cdf(-abs(mean / se), 9)
        ps.append(prob)
        for k, v in [
            ("delta", mean),
            ("se", se),
            ("ratio", ratio),
            ("ci_low", lo),
            ("ci_high", hi),
            ("p", prob),
            ("positive_folds", sum(z > 0 for z in a)),
            ("repeat1", statistics.mean(a[:5])),
            ("repeat2", statistics.mean(a[5:])),
        ]:
            equal(row[k], v)
    for row, v in zip(rows, multipletests(ps, method="holm")[1]):
        equal(row["p_holm"], v)


def main():
    study = ROOT / sys.argv[1]
    src = ROOT / sys.argv[2] / "formal"
    outputs = ROOT / "controls/audit/results"
    p = json.loads((src / "protocol.json").read_bytes())
    a = json.loads((src / "report/audit.json").read_bytes())
    ensure(
        a["protocol"] == p["id"]
        and p == json.loads((study / "controls/plan/formal/protocol.json").read_bytes()),
        "protocol mismatch",
    )
    ensure(p["parent"] == "d78e1c58721ecbae570bf24b6b7f688337184288c3986f98b1fdd501dc776814")
    for part, loc in [("parent_code", "evaluation"), ("code", "controls")]:
        for key, h in p[part].items():
            ensure(sha((study / loc / key).read_bytes()) == h, key)
    outrows = read(src / "report/runs.csv")
    closed_grid([(x["method"], int(x["repeat"]), int(x["fold"]), int(x["seed"])) for x in outrows])
    lookup = {x["key"]: x for x in outrows}
    ensure(len(lookup) == len(a["sources"]) == len(list((src / "done").glob("*.zip"))) == 60)
    parent = ROOT / "evaluation/runs/formal"
    parent_metrics = read(parent / "report/runs.csv")
    vals = {
        (z["method"], int(z["repeat"]), int(z["fold"]), int(z["seed"])): float(z["ap"])
        for z in parent_metrics
    }
    checks = json.loads((parent / "report/audit.json").read_bytes())
    ensure(
        len(vals) == 210
        and checks["protocol"] == p["parent"]
        and sha((parent / "report/runs.csv").read_bytes()) == checks["reports"]["runs.csv"]
    )
    base = study / "evaluation/splits_v1"
    ensure(
        sha((base / "manifest.json").read_bytes())
        == p["manifest"]
        == "9948d6e88bd48d3b78a4d7ab5c464171e28491940bbe457eed1f5403263af7f1"
    )
    groups = read(outputs / "control_groups.csv")
    bygroup = {v["key"]: v for v in groups}
    ensure(set(bygroup) == set(lookup) and len(groups) == 60)
    subgroup = {}
    total = 0
    hits = 0
    for job in p["jobs"]:
        key = job["key"]
        r = job["repeat"]
        f = job["fold"]
        s = job["seed"]
        m = job["method"]
        x = (src / "done" / (key + ".zip")).read_bytes()
        ensure(sha(x) == a["sources"][key], key)
        v = bundle(x)
        meta = json.loads(v["meta.json"])
        ensure(
            meta["job"] == job
            and meta["settings"] == p["settings"]
            and meta["protocol"] == p["id"]
            and meta["part"] == "test"
            and meta["parameters"] == {"static": 25288, "matched": 49864}[m]
        )
        checked_history(table(v["history.csv"]), meta)
        sp = (base / job["split"]).read_bytes()
        ensure(sha(sp) == job["split_hash"])
        test = json.loads(sp)["test"]
        rows = table(v["predictions.csv"])
        ensure([[x["gene_id"], x["symbol"]] for x in rows] == test, key)
        y = np.array([int(x["label"]) for x in rows])
        scores = np.array([float(x["score"]) for x in rows])
        other = parent / "done" / f"r{r}_f{f}_seed{s}_gate.zip"
        ensure(sha(other.read_bytes()) == checks["sources"][other.stem])
        gate = table(bundle(other.read_bytes())["predictions.csv"])
        ensure(
            [(x["gene_id"], x["symbol"], x["label"]) for x in gate]
            == [(x["gene_id"], x["symbol"], x["label"]) for x in rows]
        )
        pred = np.array([float(z["score"]) for z in gate])
        ap, auc, top = measures(y, scores)
        vals[m, r, f, s] = ap
        equal(ap, lookup[key]["ap"])
        equal(auc, lookup[key]["auroc"])
        equal(top, lookup[key]["hits20"])
        equal(measures(y, pred)[0], vals["gate", r, f, s])
        total += len(y)
        hits += sum(y)
        cached = np.load(ROOT / "controls/audit/private/membership" / f"r{r}_f{f}_seed{s}.npz")
        ensure(np.array_equal(cached["gate"], pred) and np.array_equal(y, cached["y"]))
        degree = cached["union_d"]
        q = cached["union_p"]
        frac = np.where(y == 1, 1 - q, q)
        changes = {}
        for tag in ("high", "low"):
            w = np.zeros(len(y))
            for lab in (0, 1):
                ties = defaultdict(list)
                for i in np.flatnonzero((y == lab) & (degree >= 5)):
                    ties[frac[i]].append(i)
                need = sum(map(len, ties.values())) / 3
                for value in sorted(ties, reverse=tag == "high"):
                    ix = ties[value]
                    take = min(need, len(ix))
                    w[ix] = take / len(ix)
                    need -= take
                    if need <= 0:
                        break
            ga = weighted_ap(y, pred, w)
            ca = weighted_ap(y, scores, w)
            equal(bygroup[key][tag + "_gate"], ga)
            equal(bygroup[key][tag + "_control"], ca)
            changes[tag] = ga - ca
        subgroup[m, r, f, s] = changes["high"] - changes["low"]
    ensure(total == 35796 and hits == 9552, (total, hits))
    diff = lambda m, r, f, s: vals["gate", r, f, s] - vals[m, r, f, s]
    verify_tests(outputs / "control_contrasts.csv", diff)
    verify_tests(outputs / "six_contrasts.csv", diff)
    verify_tests(
        outputs / "control_sensitivity.csv", diff, (3 * (597 / 7429) + 2 * (596 / 7430)) / 5
    )
    verify_tests(outputs / "control_interactions.csv", lambda m, r, f, s: subgroup[m, r, f, s])
    print("PASS 60 jobs, histories and checkpoints. Test rows", total, "positive occurrences", hits)
    print("PASS archived pairing, AP, AUROC, hits, stratified AP and four Holm families.")


if __name__ == "__main__":
    main()
