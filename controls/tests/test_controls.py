from pathlib import Path
import io, json, sys, zipfile
import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control_protocol import make, EXPECTED, ROOT
from control_models import StaticMix, MatchedResidual, build, run_training
import design, train, vault

torch.set_num_threads(1)


def toy():
    n = 60
    names = np.array([[str(i), "N" + str(i)] for i in range(n)])
    keys = {tuple(k): i for i, k in enumerate(names)}
    x = torch.tensor(np.random.default_rng(151).random((n, 64)), dtype=torch.float32)
    idx = torch.arange(n)
    # With six identical graphs, symmetry makes every softmax-logit gradient zero.
    b = Batch.from_data_list(
        [
            Data(x=x, edge_index=torch.stack((idx, idx.roll(-k))), node_names=names)
            for k in range(1, 7)
        ]
    )
    info = dict(batch=b, meta_x=x, meta_y=idx % 2, node2idx=keys, number_of_input_nodes=6 * n)
    s = dict(train=names[:24].tolist(), validation=names[24:32].tolist(), test=names[32:].tolist())
    return info, s


def test_plan_grid():
    parent = design.protocol("formal")
    p = make("formal")
    assert parent["id"] == p["parent"] == EXPECTED and p["id"] != parent["id"]
    assert p["settings"] == parent["settings"]
    assert (len(p["jobs"]), len(make("pilot")["jobs"])) == (60, 2)
    assert set(j["method"] for j in p["jobs"]) == {"matched", "static"}
    for m in ("static", "matched"):
        assert [(j["split_hash"], j["seed"]) for j in p["jobs"] if j["method"] == m] == [
            (j["split_hash"], j["seed"]) for j in parent["jobs"] if j["method"] == "gate"
        ]
    assert len({j["key"] for j in p["jobs"]}) == 60
    assert p["id"] == design.sha(design.encoded({k: x for k, x in p.items() if k != "id"}))


@pytest.mark.parametrize("arm,n", [("static", 25288), ("matched", 49864)])
def test_structure_shared_init_gradients(arm, n):
    p = make("formal")
    info, _ = toy()
    torch.manual_seed(72)
    gated = train.network("gate", p["settings"], info, "cpu")
    torch.manual_seed(72)
    m = build(arm, p["settings"], info, "cpu")
    assert sum(v.numel() for v in m.parameters() if v.requires_grad) == n
    for k, v in gated.state_dict().items():
        if not k.startswith("hl_gates"):
            assert torch.equal(v, m.state_dict()[k])
    for i, block in enumerate(m.hl_gates):
        linear = gated.hl_gates[i].gate[0]
        if arm == "static":
            assert isinstance(block, StaticMix)
            assert torch.equal(block.logits, linear.bias)
            assert torch.count_nonzero(block.logits) > 0
            assert sum(v.numel() for v in block.parameters()) == 64
        else:
            assert isinstance(block, MatchedResidual)
            assert torch.equal(block.affine.weight, linear.weight)
            assert not any(isinstance(z, torch.nn.Sigmoid) for z in block.modules())
    b = info["batch"]
    m.eval()
    out = m(b.x, b.edge_index, b)[-60:]
    loss = m.loss(out, info["meta_y"])
    loss.backward()
    assert torch.isfinite(out).all() and torch.isfinite(loss)
    for name, v in m.named_parameters():
        assert v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().max() > 0, name
    assert train.network.__module__ == "train"


def test_block_equations():
    info, _ = toy()
    cfg = make("formal")["settings"]
    a = build("matched", cfg, info, "cpu")
    b = build("static", cfg, info, "cpu")
    h, l = torch.randn(6, 64), torch.randn(6, 64)
    for i, layer in enumerate(a.hl_gates):
        y = layer(h, l)
        torch.testing.assert_close(
            y,
            l
            + (h if i else 0)
            + torch.nn.functional.leaky_relu(
                layer.affine(torch.cat((l, h), 1)), negative_slope=0.2
            ),
        )
        with torch.no_grad():
            layer.affine.weight.zero_()
            layer.affine.bias.zero_()
        torch.testing.assert_close(layer(h, l), l + (h if i else 0))
    for layer in b.hl_gates:
        with torch.no_grad():
            layer.logits.fill_(float(np.log(3)))
        torch.testing.assert_close(layer(h, l), 0.75 * l + 0.25 * (h - l))
        assert torch.allclose(layer(h.flip(0), l.flip(0)), layer(h, l).flip(0))
    with pytest.raises(ValueError):
        build("baseline", cfg, info, "cpu")


@pytest.mark.parametrize("arm", ["matched", "static"])
def test_resume_across_mirror(tmp_path, arm):
    import shutil

    p = make("pilot")
    j = next(x for x in p["jobs"] if x["method"] == arm)

    def run(name, stop=None):
        v = vault.Vault(tmp_path / name, tmp_path / (name + "-mirror"), p)
        info, s = toy()
        with v:
            run_training(v, j, info, s, "cpu", 2, stop)
        return v

    ref = run("clean")
    with pytest.raises(InterruptedError):
        run("paused", 3)
    assert train.network.__module__ == "train"
    shutil.rmtree(tmp_path / "paused")
    done = run("paused")
    meta, files = vault.inspect(done.path(j).read_bytes(), j, p["id"], True)
    expected = vault.unpack(ref.path(j).read_bytes())
    assert meta["part"] == "validation"
    for key in ("predictions.csv", "history.csv"):
        assert files[key] == expected[key]
    assert done.path(j).read_bytes() == done.path(j, mirror=True).read_bytes()
    last = done.path(j).stat().st_mtime_ns
    run("paused")
    assert done.path(j).stat().st_mtime_ns == last


def test_no_retained_layer_after_job(monkeypatch, tmp_path):
    import gc, weakref
    import control_models

    live = []
    create = control_models.build

    def track(*args):
        model = create(*args)
        live.append(weakref.ref(model.conv[0]))
        return model

    monkeypatch.setattr(control_models, "build", track)
    p = make("check")
    gc.collect()
    gc.disable()
    try:
        with vault.Vault(tmp_path / "r", tmp_path / "m", p) as v:
            for j in p["jobs"]:
                info, sp = toy()
                run_training(v, j, info, sp, "cpu", 1, None)
                assert all(ref() is None for ref in live)
    finally:
        gc.enable()
        gc.collect()
