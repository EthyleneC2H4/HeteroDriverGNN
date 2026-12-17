"""The fake graph exists only here. No synthetic observation is a paper result."""

import csv
import io
import json
import zipfile

import numpy as np
import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def threads():
    torch.set_num_threads(1)


def test_design():
    import design

    full = design.protocol("formal")
    jobs = full["jobs"]
    assert len(jobs) == len({j["key"] for j in jobs}) == 210
    assert len({j["split"] for j in jobs}) == 10
    for split in set(j["split"] for j in jobs):
        part = [j for j in jobs if j["split"] == split]
        assert len(part) == 21 and len({j["split_hash"] for j in part}) == 1
        assert {j["seed"] for j in part} == {1, 2, 72}
    assert len(design.protocol("check")["jobs"]) == 7
    assert design.protocol("check")["id"] != full["id"]
    assert full["settings"]["epochs"] == 2000


def test_data_tamper(tmp_path):
    import shutil

    import design

    shutil.copytree(design.ROOT / "splits_v1", tmp_path / "splits_v1")
    (tmp_path / "results").symlink_to(design.ROOT / "results")
    (tmp_path / "splits_v1/r1_f2.json").write_text("{}")
    with pytest.raises(ValueError, match="r1_f2"):
        design.validate(tmp_path)


def test_holm_and_overlap():
    from analysis import holm, paired

    assert holm([0.05, 0.001, 0.015, 0.029, 0.2]) == pytest.approx([0.1, 0.005, 0.06, 0.087, 0.2])
    r = paired(np.array([-0.03, -0.01, 0.01, 0.03] * 2 + [0.02, 0.02]), 0.25)
    assert r["delta"] == pytest.approx(0.004)
    assert r["se"] == pytest.approx((0.35 * (0.0048 - 0.00016) / 9) ** 0.5)
    assert r["df"] == 9 and r["ci_low"] < 0 < r["ci_high"]
    assert paired(np.zeros(10), 0.25)["p"] == 1
    with pytest.raises(ValueError):
        paired(np.array([0.1] * 9), 0.25)


def test_stats_reject_bad_pairs_and_collapse_seeds():
    import analysis
    import design

    rows = []
    for j in design.protocol("formal")["jobs"]:
        rows.append(
            dict(
                **j,
                ap=0.4 + (0.01 * j["fold"] if j["method"] == "gate" else 0),
                auroc=0.75,
                hits20=13,
                precision20=0.65,
                n_test=597,
                n_train=7429
            )
        )
    results = analysis.compare(rows)
    assert len(results["contrasts"]) == 5 and len(results["folds"]) == 70
    gate = next(r for r in results["contrasts"] if r["method"] == "gate")
    assert gate["delta"] == pytest.approx(0.03) and gate["df"] == 9
    assert gate["p_holm"] >= gate["p"]
    for invalid in (rows[:-1], rows + [rows[0]], [dict(rows[0], split_hash="other")] + rows[1:]):
        with pytest.raises(ValueError):
            analysis.compare(invalid)


def tiny():
    from torch_geometric.data import Batch, Data

    n = 60
    names = np.array([[str(i), "N" + str(i)] for i in range(n)])
    node2idx = {tuple(k): i for i, k in enumerate(names)}
    np.random.seed(101)
    x = torch.tensor(np.random.rand(n, 64), dtype=torch.float)
    ids = torch.arange(n)
    edges = torch.stack((ids, ids.roll(-1)))
    b = Batch.from_data_list([Data(x=x, edge_index=edges, node_names=names) for _ in range(2)])
    return dict(batch=b, meta_x=x, meta_y=ids % 2, node2idx=node2idx, number_of_input_nodes=2 * n)


def split():
    keys = [[str(i), "N" + str(i)] for i in range(60)]
    return {"train": keys[:24], "validation": keys[24:32], "test": keys[32:]}


def run_fake(tmp, name, arm, stop=None, epochs=4):
    import design
    import train
    import vault

    p = design.protocol("formal")
    j = next(x for x in p["jobs"] if x["method"] == arm)
    p["settings"].update(epochs=epochs, pretrain_epochs=3, hidden=8)
    p["id"] = design.sha(design.encoded({k: v for k, v in p.items() if k != "id"}))
    v = vault.Vault(tmp / name, tmp / (name + "-mirror"), p)
    with v:
        train.execute(v, j, tiny(), split(), "cpu", 1, stop)
    return v, j


@pytest.mark.parametrize(
    "arm,stop", [("gate", 2), ("dropedge", 2), ("graphmae", 2), ("graphmae", 4), ("emgnn", 2)]
)
def test_resume_equivalence(tmp_path, arm, stop):
    a, j = run_fake(tmp_path, "a", arm)
    with pytest.raises(InterruptedError):
        run_fake(tmp_path, "b", arm, stop)
    import shutil

    shutil.rmtree(tmp_path / "b")
    b, j = run_fake(tmp_path, "b", arm)
    with zipfile.ZipFile(a.path(j)) as first, zipfile.ZipFile(b.path(j)) as second:
        for f in ["predictions.csv", "history.csv"]:
            assert first.read(f) == second.read(f)
        for file in [first, second]:
            assert (
                len(list(csv.DictReader(io.StringIO(file.read("predictions.csv").decode())))) == 28
            )
    old = b.path(j).stat().st_mtime_ns
    run_fake(tmp_path, "b", arm)
    assert b.path(j).stat().st_mtime_ns == old
    b.path(j).write_bytes(b"bad")
    run_fake(tmp_path, "b", arm)
    assert b.path(j).read_bytes() == b.path(j, mirror=True).read_bytes()
    for m in (False, True):
        b.path(j, mirror=m).write_bytes(b"broken")
    with pytest.raises(ValueError):
        run_fake(tmp_path, "b", arm)


def test_conflicting_protocol_and_lock(tmp_path):
    import design
    import vault

    p = design.protocol("check")
    with vault.Vault(tmp_path / "a", tmp_path / "b", p):
        with pytest.raises(BlockingIOError):
            with vault.Vault(tmp_path / "a", tmp_path / "b", p):
                pass
    with pytest.raises(ValueError):
        with vault.Vault(tmp_path / "a", tmp_path / "b", design.protocol("formal")):
            pass


def test_roll_back_broken_checkpoint(tmp_path):
    with pytest.raises(InterruptedError):
        run_fake(tmp_path, "a", "graphmae", 2)
    for path in (tmp_path / "a", tmp_path / "a-mirror"):
        slots = list((path / "checkpoints").glob("*.zip"))
        assert len(slots) == 2
        max(slots, key=lambda s: s.stat().st_mtime_ns).write_bytes(b"truncated")
    a, j = run_fake(tmp_path, "a", "graphmae")
    b, j = run_fake(tmp_path, "b", "graphmae")
    with zipfile.ZipFile(a.path(j)) as f, zipfile.ZipFile(b.path(j)) as g:
        assert f.read("history.csv") == g.read("history.csv")


def test_sync_and_restore(tmp_path):
    import sync

    v, j = run_fake(tmp_path, "srv", "attention")
    dest = tmp_path / "local"
    sync.pull(str(tmp_path / "srv-mirror"), dest)
    assert (dest / "done" / v.path(j).name).read_bytes() == v.path(j).read_bytes()
    v.path(j, mirror=True).write_bytes(b"bad")
    with pytest.raises(ValueError):
        sync.pull(str(tmp_path / "srv-mirror"), dest)
    assert (dest / "done" / v.path(j).name).read_bytes() == v.path(j).read_bytes()


def test_validation_only_for_diagnostics(tmp_path):
    import design
    import train
    import vault

    p = design.protocol("pilot")
    p["settings"].update(epochs=1, hidden=8)
    j = p["jobs"][0]
    with vault.Vault(tmp_path / "a", tmp_path / "b", p) as v:
        train.execute(v, j, tiny(), split(), "cpu", 1)
        with zipfile.ZipFile(v.path(j)) as z:
            data = list(csv.DictReader(io.StringIO(z.read("predictions.csv").decode())))
            assert len(data) == 8 and {r["symbol"] for r in data} == {
                "N" + str(i) for i in range(24, 32)
            }


def test_cli_grid(tmp_path):
    import study

    study.main(["plan", "--output", str(tmp_path)])
    jobs = list(csv.DictReader((tmp_path / "formal" / "jobs.csv").open()))
    assert len(jobs) == 210 and len({r["key"] for r in jobs}) == 210
    assert not (tmp_path / "formal" / "done").exists()


def test_metrics_and_prediction_reordering():
    import analysis

    test = [["", str(i)] for i in range(30)]
    truth = {tuple(row): int(i < 10) for i, row in enumerate(test)}
    rows = [
        dict(gene_id="", symbol=str(i), score=(30 - i) / 30, label=int(i < 10)) for i in range(30)
    ]
    perf = analysis.score(rows, test, truth)
    assert (
        perf["ap"] == pytest.approx(1.0, abs=1e-13)
        and perf["auroc"] == pytest.approx(1.0, abs=1e-13)
        and perf["hits20"] == 10
        and perf["precision20"] == 0.5
    )
    for bad in [
        rows[::-1],
        rows[:-1],
        [dict(rows[0], label=0)] + rows[1:],
        [dict(rows[0], score="nan")] + rows[1:],
    ]:
        with pytest.raises(ValueError):
            analysis.score(bad, test, truth)


def test_truncated_study_has_no_inference(tmp_path):
    import analysis
    import design

    p = design.protocol("formal")
    (tmp_path / "protocol.json").write_bytes(design.encoded(p))
    with pytest.raises(ValueError, match="missing"):
        analysis.report(tmp_path)
    assert not (tmp_path / "report" / "contrasts.csv").exists()


def test_complete_reporting_and_recompute_from_predictions(tmp_path):
    import analysis
    import design
    import vault

    p = design.protocol("formal")
    splits, truth = design.validate()
    dest = tmp_path / "results"
    # Test-only rankings, with no fitted model and no results outside pytest temporary files.
    with vault.Vault(dest, tmp_path / "backup", p) as v:
        for j in p["jobs"]:
            split = splits[j["split"]]
            values = []
            for i, (a, b) in enumerate(split["test"]):
                probability = ((i * 11 + j["fold"] + design.ARMS.index(j["method"])) % 101) / 101
                values.append(dict(gene_id=a, symbol=b, label=truth[a, b], score=probability))
            meta = dict(
                job=j,
                protocol=p["id"],
                settings=p["settings"],
                part="test",
                epochs=4,
                best_epoch=3,
                pretrained_tensors=8 if j["method"] == "graphmae" else 0,
                sizes={k: len(split[k]) for k in ("train", "validation", "test")},
                parameters=4,
                elapsed_seconds=2,
                peak_bytes=None,
                env={"accelerator": "SIMULATED"},
            )
            v.commit(
                j,
                {
                    "predictions.csv": analysis.as_csv(values),
                    "meta.json": design.encoded(meta),
                    "history.csv": b"fixture",
                    "best.pt": b"fixture",
                },
            )
    analysis.report(dest)
    folder = dest / "report"
    for table, size in {
        "runs": 210,
        "contrasts": 5,
        "folds": 70,
        "summary": 7,
        "repeats": 14,
        "gate_vs_emgnn": 1,
        "fold_differences": 60,
    }.items():
        with (folder / (table + ".csv")).open() as f:
            assert len(list(csv.DictReader(f))) == size
    assert (folder / "paired_ap.pdf").read_bytes().startswith(b"%PDF")
    assert (folder / "paired_ap.eps").read_bytes().startswith(b"%!PS")
    assert len(json.loads((folder / "audit.json").read_text())["sources"]) == 210
    (dest / "done" / (p["jobs"][0]["key"] + ".zip")).write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        analysis.report(dest)


def test_auto_analysis_after_stop_at_last_job(tmp_path):
    import design
    import study

    # A finished diagnostic grid should not start another training job to regenerate reports.
    p = design.protocol("check")
    import analysis
    import vault

    splits, truth = design.validate()
    folder = tmp_path / "main" / "check"
    with vault.Vault(folder, tmp_path / "backup" / "check", p) as v:
        for j in p["jobs"]:
            split = splits[j["split"]]
            values = [
                dict(gene_id=a, symbol=b, label=truth[a, b], score=0.51)
                for a, b in split["validation"]
            ]
            meta = dict(
                job=j,
                protocol=p["id"],
                settings=p["settings"],
                part="validation",
                epochs=1,
                best_epoch=1,
                pretrained_tensors=8 if j["method"] == "graphmae" else 0,
                sizes={k: len(split[k]) for k in ("train", "validation", "test")},
                parameters=4,
                elapsed_seconds=1,
                peak_bytes=None,
                env={"accelerator": "SIMULATED"},
            )
            v.commit(
                j,
                {
                    "predictions.csv": analysis.as_csv(values),
                    "meta.json": design.encoded(meta),
                    "history.csv": b"fixture",
                    "best.pt": b"fixture",
                },
            )
    assert (
        study.main(
            [
                "run",
                "--profile",
                "check",
                "--output",
                str(tmp_path / "main"),
                "--backup",
                str(tmp_path / "backup"),
            ]
        )
        == 0
    )
    for root in ["main", "backup"]:
        assert (tmp_path / root / "check/report/runs.csv").is_file()
        assert not (tmp_path / root / "check/report/contrasts.csv").exists()


def test_external_mid_run_restore(tmp_path):
    import shutil

    import sync

    with pytest.raises(InterruptedError):
        run_fake(tmp_path, "server", "dropedge", 2)
    n, total = sync.pull(str(tmp_path / "server-mirror"), tmp_path / "laptop")
    assert n == 0 and total == 210
    shutil.rmtree(tmp_path / "server")
    shutil.rmtree(tmp_path / "server-mirror")
    sync.pull(str(tmp_path / "laptop"), tmp_path / "new")
    a, j = run_fake(tmp_path, "new", "dropedge")
    b, _ = run_fake(tmp_path, "control", "dropedge")
    with zipfile.ZipFile(a.path(j)) as result, zipfile.ZipFile(b.path(j)) as control:
        assert result.read("predictions.csv") == control.read("predictions.csv")
        assert "resume" in (tmp_path / "new" / "events.jsonl").read_text()


def test_checksum_blocks_invalid_mirror_report(tmp_path):
    import design
    import sync

    v, j = run_fake(tmp_path, "server", "baseline")
    report = tmp_path / "server-mirror" / "report"
    report.mkdir()
    (report / "runs.csv").write_bytes(b"corrupt")
    (report / "audit.json").write_bytes(
        design.encoded({"protocol": v.id, "sources": {}, "reports": {"runs.csv": "invalid"}})
    )
    with pytest.raises(ValueError):
        sync.check_report(tmp_path / "server-mirror", v.plan)


def test_reject_other_protocol_before_restore(tmp_path):
    import study

    v, j = run_fake(tmp_path, "old", "focal")
    (tmp_path / "mirror").mkdir()
    (tmp_path / "old-mirror").rename(tmp_path / "mirror" / "formal")
    with pytest.raises(ValueError):
        study.main(
            ["restore", "--output", str(tmp_path / "new"), "--backup", str(tmp_path / "mirror")]
        )
    assert not (tmp_path / "new" / "formal" / "protocol.json").exists()


def test_release_launcher_without_gpu(tmp_path):
    import os
    import subprocess
    import sys

    import design

    script = design.ROOT / "run_server.sh"
    assert script.exists()
    env = dict(
        os.environ,
        PYTHON=sys.executable,
        OUTPUT_DIR=str(tmp_path / "work"),
        BACKUP_DIR=str(tmp_path / "mirror"),
    )
    subprocess.run(["bash", str(script), "plan"], cwd=tmp_path, env=env, check=True)
    assert (tmp_path / "work/formal/jobs.csv").exists()
    assert not (tmp_path / "work/formal/done").exists()
    assert subprocess.run(["bash", str(script), "invalid"], cwd=tmp_path, env=env).returncode != 0


def test_reject_late_environment_switch(tmp_path):
    v, j = run_fake(tmp_path, "train", "gate")
    import study

    with pytest.raises(ValueError, match="environment"):
        study.check_environment(v, {"device": "cuda", "python": "incompatible"})


def test_holm_ties_apply_stepdown_monotonicity():
    import analysis

    assert len(analysis.holm([0.04, 0.04, 0.005, 0.06, 0.04])) == 5
    assert analysis.holm([0.04, 0.04, 0.005, 0.06, 0.04]) == pytest.approx(
        [0.16, 0.16, 0.025, 0.16, 0.16]
    )
