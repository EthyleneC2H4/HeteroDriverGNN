"""Public replay must work in an ordinary checkout without private model files."""

from pathlib import Path
import csv
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_packages_or_cwd_assumptions(tmp_path):
    r = subprocess.run(
        [sys.executable, "-S", str(ROOT / "verify_study.py")],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert r.returncode == 0, r.stderr
    assert "210 initial fits" in r.stdout and "60 controls" in r.stdout
    assert "161,082" in r.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "error", ["missing", "repeated", "wrong_split", "wrong_stage", "bad_ap", "wrong_n"]
)
def test_reject_invalid_control_records(error):
    from verify_study import control_jobs, check_rows

    with (ROOT / "results/repeated/controls/control_runs.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    jobs = control_jobs()
    assert len(check_rows(data, jobs)) == 60
    if error == "missing":
        data.pop()
    elif error == "repeated":
        data[1] = data[0]
    elif error == "wrong_split":
        data[0]["split_hash"] = data[-1]["split_hash"]
    elif error == "wrong_stage":
        data[0]["part"] = "validation"
    elif error == "bad_ap":
        data[0]["ap"] = "nan"
    else:
        data[0]["n_test"] = "596"
    with pytest.raises(ValueError):
        check_rows(data, jobs)


def test_changed_table_is_rejected(tmp_path):
    from verify_study import verify_checksums
    import shutil

    shutil.copytree(ROOT / "results/repeated", tmp_path / "tables")
    target = tmp_path / "tables/controls/control_contrasts.csv"
    target.write_bytes(target.read_bytes() + b"0\n")
    with pytest.raises(ValueError, match="control_contrasts"):
        verify_checksums(tmp_path / "tables")


def test_swapped_cpu_record_is_rejected():
    from verify_study import check_cpu, records, DATA

    runs = records(DATA / "metrics/runs.csv") + records(
        DATA / "controls/control_runs.csv"
    )
    cpu = records(DATA / "audit/cpu_all.csv")
    check_cpu(runs, cpu)
    cpu[0]["key"], cpu[1]["key"] = cpu[1]["key"], cpu[0]["key"]
    with pytest.raises(ValueError):
        check_cpu(runs, cpu)
