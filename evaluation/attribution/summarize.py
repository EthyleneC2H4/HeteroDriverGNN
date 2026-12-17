"""Summarize only after all 9 per-gene profiles have passed coverage and provenance checks."""

from itertools import combinations
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import hashlib

base = Path(__file__).resolve().parent


def ranks(frame):
    return frame.groupby("feature").normalized.mean().sort_values(ascending=False)


def validate_grid(f, features, ids):
    if not {"feature", "normalized", "meta_index"} <= set(f):
        raise ValueError("missing columns")
    if not (np.isfinite(f.normalized).all() and f.normalized.between(0, 1.000001).all()):
        raise ValueError("nonfinite or invalid attribution")
    if (
        set(f.meta_index) != set(ids)
        or set(f.feature) != set(features)
        or len(f) != len(ids) * len(features)
        or f.duplicated(["meta_index", "feature"]).any()
    ):
        raise ValueError("incomplete grid")


def correlate(a, b):
    return dict(
        rho=float(spearmanr(a, b.loc[a.index]).statistic),
        top10_overlap=len(set(a.index[:10]) & set(b.index[:10])),
        first_a=a.index[0],
        first_b=b.index[0],
    )


def main():
    inp = base / "inputs"
    target = pd.read_csv(inp / "IG_shared_test_positives.csv", keep_default_na=False)
    flags = set(pd.read_csv(inp / "legacy_key_review.csv").test_symbol)
    features = sorted(pd.read_csv(inp / "legacy72_zero.csv").feature.unique())
    if len(features) != 64 or len(target) != 199:
        raise ValueError("profile size")
    refnames = ("zero", "train_mean", "negative")
    seeds = (72, 1, 2)
    prof = {}
    means = []
    diag = []
    match = []
    corr = []
    across = []
    for seed in seeds:
        ids = dict(zip(target["meta_idx_seed" + str(seed)], target.symbol))
        oldset = set(pd.read_csv(inp / f"legacy{seed}_zero.csv").meta_index)
        for ref in refnames:
            p = base / "results" / f"seed{seed}_{ref}.csv"
            f = pd.read_csv(p, keep_default_na=False)
            validate_grid(f, features, ids)
            if not (
                f.symbol.eq(f.meta_index.map(ids)).all()
                and f.flagged.eq(f.symbol.isin(flags)).all()
                and f.legacy_cohort.eq(f.meta_index.isin(oldset)).all()
                and f.seed.eq(seed).all()
                and f.reference.eq(ref).all()
            ):
                raise ValueError(p)
            if not np.isfinite(
                f[
                    [
                        "output_change",
                        "completeness_error",
                        "prediction_error",
                        "raw",
                        "reference_value",
                    ]
                ].values
            ).all():
                raise ValueError("invalid IG values")
            if f.prediction_error.max() >= 1.0e-4:
                raise ValueError("prediction mismatch")
            if not np.allclose(
                f.normalized,
                f.raw / (f.groupby("meta_index").raw.transform("max") + 1.0e-9),
                rtol=1.0e-5,
                atol=1.0e-6,
            ):
                raise ValueError("normalization mismatch")
            g = f.drop_duplicates("meta_index")
            err = g.completeness_error.abs()
            diag.append(
                dict(
                    seed=seed,
                    reference=ref,
                    targets=len(g),
                    median_abs_error=err.median(),
                    p95_abs_error=err.quantile(0.95),
                    max_abs_error=err.max(),
                    max_prediction_error=g.prediction_error.max(),
                    n_abs_error_over_0_05=int((err > 0.05).sum()),
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                )
            )
            for name, df, n in [
                ("common199", f, 199),
                ("unflagged196", f[~f.flagged], 196),
                ("legacy20", f[f.legacy_cohort], 20),
            ]:
                if df.meta_index.nunique() != n:
                    raise ValueError("wrong cohort")
                r = ranks(df)
                prof[seed, ref, name] = r
                means.extend(
                    dict(
                        cohort=name,
                        seed=seed,
                        reference=ref,
                        feature=k,
                        mean_normalized=v,
                        rank=i + 1,
                    )
                    for i, (k, v) in enumerate(r.items())
                )
            old = inp / f"legacy{seed}_{ref}.csv"
            if old.exists():
                prev = pd.read_csv(old).rename(columns={"normalized_importance": "normalized"})
                orig = ranks(prev)
                new = prof[seed, ref, "legacy20"]
                match.append(
                    dict(
                        seed=seed,
                        reference=ref,
                        max_abs_change=(orig - new).abs().max(),
                        **correlate(orig, new),
                    )
                )
    for name in ("common199", "unflagged196", "legacy20"):
        for seed in seeds:
            for a, b in combinations(refnames, 2):
                corr.append(
                    dict(
                        cohort=name,
                        seed=seed,
                        reference_a=a,
                        reference_b=b,
                        **correlate(prof[seed, a, name], prof[seed, b, name]),
                    )
                )
        if name != "legacy20":
            for ref in refnames:
                for a, b in combinations(seeds, 2):
                    across.append(
                        dict(
                            cohort=name,
                            reference=ref,
                            seed_a=a,
                            seed_b=b,
                            **correlate(prof[a, ref, name], prof[b, ref, name]),
                        )
                    )
    output = base / "summary"
    output.mkdir(exist_ok=True)
    for name, rows in [
        ("mean_profiles", means),
        ("numerics", diag),
        ("legacy_reproduction", match),
        ("reference_pairs", corr),
        ("checkpoint_pairs", across),
    ]:
        pd.DataFrame(rows).to_csv(output / (name + ".csv"), index=False)
    print(pd.DataFrame(corr).head(9).to_string(index=False))
    print(pd.DataFrame(diag).drop(columns="sha256").to_string(index=False))
    print(pd.DataFrame(match).to_string(index=False))


if __name__ == "__main__":
    main()
