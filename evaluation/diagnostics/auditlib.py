"""Core checks for the retrospective audit. All scores use the archived splits."""

from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import t

seeds = (72, 1, 2)
folds = tuple((r, f) for r in (1, 2) for f in range(1, 6))
root = Path(__file__).resolve().parent


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def graph(edges, idx, n):
    """Collapse network copies by exact original meta key. Incoming edges only."""
    source, target = idx[edges[0]], idx[edges[1]]
    keep = source != target
    a = csr_matrix(
        (np.ones(keep.sum(), dtype=np.int32), (target[keep], source[keep])), shape=(n, n)
    )
    a.data.fill(1)
    return a


def training_neighbours(g, test, tr, y):
    test, tr = np.asarray(test), np.asarray(tr)
    check(
        not np.intersect1d(test, tr).size and len(np.unique(tr)) == len(tr), "split contamination"
    )
    a = g[test][:, tr]
    degree = a.getnnz(axis=1)
    positive = a @ y[tr]
    frac = np.divide(positive, degree, out=np.full(len(test), np.nan), where=degree > 0)
    return degree, frac


def thirds(y, h, eligible, blocks=None):
    """Uniform fractional allocation of a tied boundary within each label and block."""
    lo, hi = np.zeros(len(y)), np.zeros(len(y))
    blocks = np.zeros(len(y), int) if blocks is None else blocks
    for c in (0, 1):
        for b in np.unique(blocks):
            ix = np.where(eligible & (y == c) & (blocks == b))[0]
            if not ix.size:
                continue
            x = h[ix]
            check(np.isfinite(x).all(), "invalid h")
            _, inverse, count = np.unique(x, return_inverse=True, return_counts=True)
            left = np.cumsum(count) - count
            right = len(x) - left - count
            for out, start in ((lo, left), (hi, right)):
                out[ix] = np.clip((len(x) / 3 - start) / count, 0, 1)[inverse]
    for c in (0, 1):
        check(
            lo[y == c].sum() > 0 and np.isclose(lo[y == c].sum(), hi[y == c].sum()),
            "class prevalence",
        )
    return lo, hi


def shuffled_nodes(b, d, seed):
    check(len(b) == len(d) and (d >= 0).all(), "degrees")
    bins = np.where(d == 0, -1, np.floor(np.log2(np.maximum(1, d)))).astype(int)
    rng = np.random.default_rng(seed)
    out = np.arange(len(d))
    for m in np.unique(b):
        for k in np.unique(bins[b == m]):
            pos = np.flatnonzero((b == m) & (bins == k))
            out[pos] = rng.permutation(pos)
    check(
        (b[out] == b).all() and (bins[out] == bins).all() and np.unique(out).size == len(d),
        "permutation",
    )
    return out


def replace_gate(orig, b, kind, perm=None):
    import torch

    if kind == "smooth":
        return torch.ones_like(orig)
    if kind == "shuffle":
        return orig[perm]
    if kind == "mean":
        sums = orig.new_zeros((int(b.max()) + 1, orig.shape[1]))
        sums.index_add_(0, b, orig)
        return (sums / torch.bincount(b).to(orig.dtype).unsqueeze(1))[b]
    raise ValueError("intervention")


def paired(x):
    x = np.asarray(x, dtype=float)
    check(x.shape == (10,) and np.isfinite(x).all(), "expected ten folds")
    mu = float(x.mean())
    se = float(np.sqrt(0.35 * np.var(x, ddof=1)))
    half = t.ppf(0.975, 9) * se
    return dict(
        delta=mu,
        se=se,
        low=mu - half,
        high=mu + half,
        p=2 * t.sf(abs(mu) / se, 9) if se > 1e-14 else 1.0,
        wins=int((x > 0).sum()),
        min_fold=x.min(),
        max_fold=x.max(),
        repeat1=x[:5].mean(),
        repeat2=x[5:].mean(),
        min_loo=((x.sum() - x) / 9).min(),
        max_loo=((x.sum() - x) / 9).max(),
    )


def paired_grid(records):
    d = {(i, j, s): float(x) for i, j, s, x in records}
    check(
        len(d) == len(records) == 30 and set(d) == {(r, f, s) for r, f in folds for s in seeds},
        "incomplete or duplicate grid",
    )
    return paired([np.mean([d[r, f, s] for s in seeds]) for r, f in folds])


def checked_scores(current, saved):
    a, b = map(np.asarray, (current, saved))
    check(
        a.shape == b.shape and a.size > 0 and np.isfinite(a).all() and np.isfinite(b).all(),
        "bad predictions",
    )
    err = float(abs(a - b).max())
    check(err <= 1e-4, f"replay difference {err}")
    return err


def holm(values):
    ps = np.asarray(values, float)
    order = np.argsort(ps)
    result = np.empty_like(ps)
    result[order] = np.minimum(1, np.maximum.accumulate(ps[order] * np.arange(len(ps), 0, -1)))
    return result
