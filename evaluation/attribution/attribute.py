"""Held-out gene-wise IG of the archived checkpoints. No inference from new test scores."""

from pathlib import Path
import os, sys, time, json, csv
import numpy as np
import torch

base = Path(__file__).resolve().parent
inp = base / "inputs"
out = base / "results"
out.mkdir(exist_ok=True)


def integrate(x, ref, f, ids, n_steps=50):
    points, weights = np.polynomial.legendre.leggauss(n_steps)
    diff = x - ref
    with torch.no_grad():
        change = f(x)[ids] - f(ref.expand_as(x))[ids]
    # Share forward activations across a batch of targets, use one exact
    # vector-Jacobian product per target. Never average before abs().
    grad = torch.zeros((len(ids), *x.shape), device=x.device, dtype=x.dtype)
    for a, w in zip((points + 1) / 2, weights / 2):
        z = (ref + float(a) * diff).requires_grad_()
        scores = f(z)[ids]
        for i, val in enumerate(scores.unbind()):
            dx = torch.autograd.grad(val, z, retain_graph=i < len(ids) - 1)[0]
            grad[i].add_(dx, alpha=float(w))
    ig = grad.mul_(diff)
    residual = ig.sum(dim=(1, 2), dtype=torch.float64) - change.double()
    raw = ig.abs().sum(dim=1)
    return raw, raw / (raw.max(dim=1, keepdim=True).values + 1.0e-9), residual


def run():
    import pandas as pd

    sys.path.insert(0, str(base.parent))
    import design, train
    from src.data.loader import FEATURES_ORDER
    from vault import atomic

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = "cuda"
    known = design.validate()[1]
    plan = design.protocol("formal")
    info = train.load_graph(device, known)
    b = info["batch"]
    n = len(b.x)
    x = torch.cat([b.x, info["meta_x"]])
    table = pd.read_csv(inp / "IG_shared_test_positives.csv", keep_default_na=False)
    assert len(table) == 199
    flags = set(pd.read_csv(inp / "legacy_key_review.csv").test_symbol)
    assert sum(table.symbol.isin(flags)) == 3
    start = time.monotonic()
    for seed in (2, 72, 1):
        checkpoint = torch.load(inp / f".run{seed}.pt", map_location="cpu", weights_only=True)
        model = train.network("gate", plan["settings"], info, device)
        model.load_state_dict(checkpoint["weights"], strict=True)
        model.eval().requires_grad_(False)
        train.sparse_gcn(model)

        def predict(z):
            return model(z, b.edge_index, b, captum=True)[n:, 1]

        ids = torch.tensor(table["meta_idx_seed" + str(seed)].values, dtype=torch.long)
        assert all(
            info["node2idx"][(a, d)] == int(i)
            for a, d, i in zip(table.gene_key_field_1, table.symbol, ids)
        )
        tr = checkpoint["train"]
        y = info["meta_y"].cpu()
        assert (
            torch.isin(ids, checkpoint["test"]).all()
            and (y[ids] == 1).all()
            and not torch.isin(ids, tr).any()
        )
        labelled = {info["node2idx"][k] for k in known}
        assert set(tr.tolist()) <= labelled
        with torch.no_grad():
            logpred = predict(x)
            err = (logpred.exp().cpu() - checkpoint["scores"]).abs().max().item()
            assert err < 1e-4, err
        neg = tr[y[tr] == 0]
        print("seed", seed, "verified probabilities", err, "negative labels", len(neg), flush=True)
        X = info["meta_x"].cpu()
        refs = dict(zero=torch.zeros(64), train_mean=X[tr].mean(0), negative=X[neg].mean(0))
        legacy = pd.read_csv(inp / f"legacy{seed}_zero.csv")
        prev = set(legacy.meta_index.tolist())
        assert len(prev) == 20
        order = sorted(range(len(ids)), key=lambda i: int(ids[i]) not in prev)
        for name, vec in refs.items():
            ref = vec.to(device)
            obs = []
            with torch.no_grad():
                delta = logpred - predict(ref.expand_as(x))
            old = inp / f"legacy{seed}_{name}.csv"
            comp = pd.read_csv(old).set_index(["meta_index", "feature"]) if old.exists() else None
            path = out / f"seed{seed}_{name}.csv"
            if path.exists():
                assert len(pd.read_csv(path)) == 199 * 64
                continue
            for k in range(0, len(order), 10):
                idx = ids[order[k : k + 10]].to(device)
                raw, norm, res = integrate(x, ref, predict, idx)
                raw, norm, res = raw.cpu(), norm.cpu(), res.cpu()
                assert torch.isfinite(norm).all() and torch.isfinite(res).all()
                for i, (pos, ident) in enumerate(zip(order[k : k + 10], idx.tolist())):
                    symbol = table.symbol.iloc[pos]
                    for j, feature in enumerate(FEATURES_ORDER):
                        obs.append(
                            dict(
                                seed=seed,
                                reference=name,
                                meta_index=ident,
                                symbol=symbol,
                                flagged=symbol in flags,
                                legacy_cohort=ident in prev,
                                feature=feature,
                                raw=float(raw[i, j]),
                                normalized=float(norm[i, j]),
                                completeness_error=float(res[i]),
                                output_change=float(delta[ident]),
                                prediction_error=err,
                                reference_value=float(vec[j]),
                            )
                        )
                if k == 10 and comp is not None:
                    sample = pd.DataFrame(obs).set_index(["meta_index", "feature"])
                    saved = comp.loc[sample.index].normalized_importance
                    rho = sample.normalized.corr(saved, method="spearman")
                    mae = (sample.normalized - saved).abs().mean()
                    print("legacy comparison", seed, name, "rho", rho, "MAE", mae, flush=True)
                    assert rho > 0.98 and mae < 0.02
                if k % 50 == 0 or k == 190:
                    print(
                        seed,
                        name,
                        k + len(idx),
                        "targets after",
                        round(time.monotonic() - start),
                        "s",
                        flush=True,
                    )
            atomic(path, pd.DataFrame(obs).to_csv(index=False).encode())
    print("COMPLETE", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    run()
