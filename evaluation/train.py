"""Full-batch transductive training. No outer test labels during model selection."""

import csv
import io
import json
import os
import platform
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric
from torch_geometric.nn import GCNConv

from design import ROOT, encoded, require
from reference.model import EMGNN
from src.data.loader import load_multi_network_data
from src.models.emgnn_improved import EMGNNImproved
from src.training.pretrain_graphmae import GraphMAE, load_pretrained_weights

stop_requested = False


def stop(signum, frame):
    global stop_requested
    stop_requested = True


def load_graph(device, known):
    # Ignore loader's historical split. Every run takes membership from the frozen manifest.
    f = ROOT / "splits_v1/r1_f1.json"
    order = json.loads(f.read_bytes())["dataset_names"]
    cwd = os.getcwd()
    try:
        os.chdir(ROOT)
        _, info = load_multi_network_data(order, split_file=str(f))
    finally:
        os.chdir(cwd)
    require(
        info["batch"].x.shape == (90127, 64) and info["batch"].edge_index.shape == (2, 7862941),
        "unexpected graph shape",
    )
    require(
        all(info["meta_y"][info["node2idx"][k]].item() == y for k, y in known.items()),
        "label mismatch",
    )
    for k in ["batch", "meta_x", "meta_y"]:
        info[k] = info[k].to(device)
    return info


def dump(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def rng(device):
    kind, keys, i, z, x = np.random.get_state()
    return dict(
        py=random.getstate(),
        np=(kind, keys.tolist(), i, z, x),
        cpu=torch.get_rng_state(),
        gpu=torch.cuda.get_rng_state() if device == "cuda" else None,
    )


def restore_rng(state, device):
    random.setstate(state["py"])
    np.random.set_state(state["np"])
    torch.set_rng_state(state["cpu"])
    if device == "cuda":
        torch.cuda.set_rng_state(state["gpu"])


def table(rows):
    buff = io.StringIO()
    writer = csv.DictWriter(buff, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buff.getvalue().encode()


def environment(device):
    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        pyg=torch_geometric.__version__,
        numpy=np.__version__,
        device=device,
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
        accelerator=torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
    )


class _FixedSpMM(torch.autograd.Function):
    """GCN edge weights and topology have no gradients. Cache both orientations."""
    @staticmethod
    def forward(ctx, adj, adj_t, dense):
        ctx.save_for_backward(adj_t)
        return torch.sparse.mm(adj, dense)

    @staticmethod
    def backward(ctx, grad):
        (adj_t,) = ctx.saved_tensors
        return None, None, torch.sparse.mm(adj_t, grad.contiguous())


def sparse_gcn(net):
    """Compute the original normalized propagation without E x hidden messages."""
    from torch_geometric.nn.conv.gcn_conv import gcn_norm
    from torch_geometric.utils import to_torch_csr_tensor
    from types import MethodType
    cache = {}
    def forward(layer, x, edge_index, edge_weight=None):
        require(edge_weight is None and layer.flow == 'source_to_target'
                and layer.normalize and not layer.improved and layer.add_self_loops,
                'Unsupported graph convolution settings')
        k = (x.size(0),x.device,x.dtype)
        stored = cache.get(k)
        # DropEdge creates a new edge list at each training step. Keep the original
        # tensor alive to avoid matching a recycled address. Never cache trainable values.
        if stored is None or stored[0] is not edge_index or stored[1]!=edge_index._version:
            with torch.no_grad():
                edges, weights = gcn_norm(edge_index, num_nodes=x.size(0),dtype=x.dtype)
                shape = (x.size(0), x.size(0))
                adj = to_torch_csr_tensor(edges.flip(0),weights,size=shape)
                adj_t = to_torch_csr_tensor(edges,weights,size=shape)
                cache[k] = (edge_index,edge_index._version,adj,adj_t)
        adj, adj_t = cache[k][2:]
        out = _FixedSpMM.apply(adj, adj_t, layer.lin(x))
        return out + layer.bias if layer.bias is not None else out
    for layer in net.modules():
        if isinstance(layer, GCNConv):
            layer.forward = MethodType(forward,layer)


def network(arm, s, info, device):
    args = SimpleNamespace(
        **s,
        gcn=True,
        gat=False,
        gin=False,
        nb_heads=1,
        heterophily_aware=arm == "gate",
        cross_network_attention=arm == "attention",
        drop_edge_rate=s["dropedge"] if arm == "dropedge" else 0.0,
        focal_gamma=s["gamma"] if arm == "focal" else 0.0,
    )
    params = dict(
        nfeat=64,
        hidden_channels=s["hidden"],
        n_layers=s["n_layers"],
        nclass=2,
        args=args,
        data=info["batch"],
        meta_x=info["meta_x"],
        node2idx=info["node2idx"],
    )
    model = (
        EMGNN(**params)
        if arm == "emgnn"
        else EMGNNImproved(
            **params,
            norm_type="none",
            use_residual=True,
            use_network_weights=True,
            label_smoothing=s["label_smoothing"],
        )
    )
    model.meta_edge_index = model.meta_edge_index.to(device)
    return model.to(device)


def split_indices(info, split, part, device):
    return torch.tensor(
        [info["node2idx"][tuple(k)] for k in split[part]], dtype=torch.long, device=device
    )


def execute(v, job, info, split, device, interval, step_budget=None):
    if v.completed(job):
        return "skipped"
    s = v.plan["settings"]
    key = job["key"]
    arm = job["method"]
    seed = job["seed"]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    env = environment(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    b = info["batch"]
    y = info["meta_y"]
    n = info["number_of_input_nodes"]
    tr = split_indices(info, split, "train", device)
    va = split_indices(info, split, "validation", device)
    model = network(arm, s, info, device)
    pre = s["pretrain_epochs"] if arm == "graphmae" else 0
    mae = (
        GraphMAE(64, s["hidden"], s["n_layers"], mask_ratio=s["mae_mask"]).to(device)
        if pre
        else None
    )
    sparse_gcn(model)
    if mae is not None:
        sparse_gcn(mae)
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
    sch = (
        None
        if arm == "emgnn"
        else torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=s["epochs"], eta_min=s["eta_min"]
        )
    )
    mopt = (
        torch.optim.Adam(mae.parameters(), lr=s["mae_lr"], weight_decay=s["mae_weight_decay"])
        if pre
        else None
    )
    history = []
    best = None
    best_epoch = 0
    best_loss = float("inf")
    bad = 0
    transfer = 0
    elapsed = 0.0
    seq, latest = v.latest(job)
    if latest is not None:
        c = torch.load(io.BytesIO(latest), weights_only=True, map_location="cpu")
        for k in ["device", "torch", "pyg", "numpy", "threads", "cuda", "python"]:
            require(env[k] == c["env"][k], f"{key}: resume environment changed: {k}")
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        if sch:
            sch.load_state_dict(c["sch"])
        if c["mae"] is not None:
            mae.load_state_dict(c["mae"])
            mopt.load_state_dict(c["mopt"])
        history = c["history"]
        best = c["best"]
        best_epoch = c["best_epoch"]
        bad = c["bad"]
        best_loss = c["best_loss"]
        elapsed = c["elapsed"]
        transfer = c["transfer"]
        restore_rng(c["rng"], device)
        del c, latest
    v.record("resume" if seq else "start", key=key, steps=len(history), env=env)
    if seq:
        print("resume", key, "after", len(history), "steps", flush=True)

    def spent():
        return elapsed + time.monotonic() - start

    def forward():
        return model(b.x, b.edge_index, b)[n:]

    initial = len(history)
    while len(history) < pre + s["epochs"] and bad < s["patience"]:
        step = len(history) + 1
        if step <= pre:
            phase = "pretrain"
            epoch = step
            mae.train()
            mopt.zero_grad(set_to_none=True)
            lr = mopt.param_groups[0]["lr"]
            loss = mae(b.x, b.edge_index)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                mae.parameters(), float("inf"), error_if_nonfinite=True
            )
            mopt.step()
            val = None
            if step == pre:
                transfer = load_pretrained_weights(model, mae.encoder.state_dict())
                require(transfer == 2 + 2 * s["n_layers"], "incomplete encoder transfer")
                mae = mopt = None
        else:
            phase = "fit"
            epoch = step - pre
            model.train()
            opt.zero_grad(set_to_none=True)
            lr = opt.param_groups[0]["lr"]
            out = forward()[tr]
            loss = F.nll_loss(out, y[tr]) if arm == "emgnn" else model.loss(out, y[tr])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float("inf") if arm == "emgnn" else s["grad_clip"],
                error_if_nonfinite=True,
            )
            opt.step()
            if sch:
                sch.step()
            model.eval()
            with torch.no_grad():
                val = float(F.nll_loss(forward()[va], y[va]))
            require(np.isfinite(val), f"nonfinite validation loss for {key}")
            if val < best_loss:
                best_loss = val
                best_epoch = epoch
                bad = 0
                best = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
        value = loss.detach().item()
        require(np.isfinite(value), f"nonfinite training loss for {key}")
        history.append(
            dict(phase=phase, epoch=epoch, lr=lr, loss=value, grad_norm=float(norm), val_nll=val)
        )
        pause = stop_requested or (step_budget is not None and step - initial >= step_budget)
        if (
            pause
            or step % interval == 0
            or step in (1, pre, pre + s["epochs"])
            or bad >= s["patience"]
        ):
            seq += 1
            state = dict(
                env=env,
                model=model.state_dict(),
                opt=opt.state_dict(),
                sch=sch.state_dict() if sch else None,
                mae=mae.state_dict() if step < pre else None,
                mopt=mopt.state_dict() if step < pre else None,
                history=history,
                best=best,
                best_loss=best_loss,
                best_epoch=best_epoch,
                bad=bad,
                transfer=transfer,
                elapsed=spent(),
                rng=rng(device),
            )
            v.snapshot(job, seq, dump(state))
            del state
            v.record(
                "checkpoint",
                key=key,
                step=step,
                stage=phase,
                epoch=epoch,
                val_nll=val,
                best_epoch=best_epoch,
                seconds=spent(),
            )
            if step == 1 or step % 100 == 0 or pause:
                print(key, phase, epoch, "seconds", round(spent(), 2), flush=True)
            if pause:
                raise InterruptedError("stopped after verified update")
    require(best is not None, "no best weights")
    model.load_state_dict(best)
    model.eval()
    part = "test" if v.plan["profile"] == "formal" else "validation"
    selected = split_indices(info, split, part, device)
    with torch.no_grad():
        scores = forward()[selected, 1].exp().cpu().tolist()
    require(np.isfinite(scores).all(), "invalid predictions")
    preds = [
        dict(gene_id=k[0], symbol=k[1], label=l, score=p)
        for k, l, p in zip(split[part], y[selected].cpu().tolist(), scores)
    ]
    meta = dict(
        protocol=v.id,
        job=job,
        settings=s,
        env=env,
        best_epoch=best_epoch,
        val_nll=best_loss,
        epochs=len(history) - pre,
        pretrained_tensors=transfer,
        part=part,
        elapsed_seconds=spent(),
        parameters=sum(p.numel() for p in model.parameters()),
        peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        sizes={k: len(split[k]) for k in ["train", "validation", "test"]},
    )
    v.commit(
        job,
        {
            "meta.json": encoded(meta),
            "history.csv": table(history),
            "predictions.csv": table(preds),
            "best.pt": dump({k: w.cpu() for k, w in best.items()}),
        },
    )
    return "finished"
