"""Check both frozen plans and the published results. Use --statistics for CPU-only replay."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/repeated"
sys.path.insert(0, str(ROOT / "controls"))
from control_protocol import COUNTS, make
from design import require
from replay import check, read_runs


def records(file):
    with file.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_checksums(directory):
    seen = set()
    for line in (directory / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        f = directory / name
        require(
            f.resolve().is_relative_to(directory.resolve()) and name not in seen, name
        )
        require(
            hashlib.sha256(f.read_bytes()).hexdigest() == digest,
            f"Changed file: {name}",
        )
        seen.add(name)
    csv_names = {p.relative_to(directory).as_posix() for p in directory.rglob("*.csv")}
    require(
        len(csv_names) == 47 and csv_names.issubset(seen),
        "Incomplete evidence manifest",
    )


def control_jobs():
    """Reconstruct all three grids. Only the formal one contributes test results."""
    for profile in ("check", "pilot", "formal"):
        folder = ROOT / "controls/plan" / profile
        plan = make(profile)
        require(
            plan == json.loads((folder / "protocol.json").read_bytes()),
            f"Changed {profile} plan",
        )
        jobs = plan["jobs"]
        grid = [{k: str(v) for k, v in job.items()} for job in jobs]
        require(grid == records(folder / "jobs.csv"), f"Changed {profile} job list")
    return jobs


def check_rows(rows, jobs):
    pending = {j["key"]: j for j in jobs}
    sizes = {}
    for j in jobs:
        file = j["split"]
        if file not in sizes:
            split = json.loads((ROOT / "evaluation/splits_v1" / file).read_bytes())
            sizes[file] = (len(split["train"]), len(split["test"]))
    for r in rows:
        key = r["key"]
        job = pending.pop(key, None)
        require(
            job and all(r[k] == str(v) for k, v in job.items()),
            f"Invalid control: {key}",
        )
        require(r["profile"] == "formal" and r["part"] == "test", key)
        require((int(r["n_train"]), int(r["n_test"])) == sizes[r["split"]], key)
        require(
            r["n_test"] == r["n_scored"]
            and int(r["parameters"]) == COUNTS[r["method"]],
            key,
        )
        require(1 <= int(r["best_epoch"]) <= int(r["epochs"]) <= 2000, key)
        require(all(0 <= float(r[k]) <= 1 for k in ("ap", "auroc", "precision20")), key)
        require(int(r["hits20"]) / 20 == float(r["precision20"]), key)
    require(not pending and len(rows) == 60, "Incomplete set of controls")
    return rows


def check_cpu(runs, cpu):
    """Check the saved cross-device audit. This step does not require loading any weights."""
    pending = {row["key"]: row for row in runs}
    require(len(pending) == len(runs) == 270, "Invalid combined grid")
    total = 0
    for row in cpu:
        key = row["key"]
        raw = pending.pop(key, None)
        require(
            raw and all(raw[k] == row[k] for k in ("method", "repeat", "fold", "seed")),
            key,
        )
        require(row["n"] == raw["n_test"], key)
        require(
            math.isclose(
                float(row["archive_ap"]), float(raw["ap"]), abs_tol=1e-12, rel_tol=0
            ),
            key,
        )
        diff = abs(float(row["archive_ap"]) - float(row["cpu_ap"]))
        require(math.isclose(diff, float(row["abs_ap_error"]), abs_tol=1e-12), key)
        require(diff < 1e-5 and 0 <= float(row["max_abs_error"]) < 1e-6, key)
        require(
            row["identical_top20"] == "True" and int(row["different_hits"]) == 0, key
        )
        total += int(row["n"])
    require(not pending and total == 161082, "Incomplete CPU replay record")
    return total


def replay_tables():
    import pandas as pd

    def run(*args):
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True)

    for script in ("check_tables.py", "check_gate.py", "check_controls.py"):
        run(DATA / script)
    with TemporaryDirectory() as temp:
        out = Path(temp)
        initial = DATA / "metrics/runs.csv"
        run("evaluation/replay.py", initial, "--out", out / "metrics")
        run(
            "controls/paired_controls.py",
            initial,
            DATA / "controls/control_runs.csv",
            "--groups",
            DATA / "controls/control_groups.csv",
            "--output",
            out / "controls",
        )
        for group, count in (("metrics", 7), ("controls", 6)):
            rebuilt = list((out / group).glob("*.csv"))
            require(len(rebuilt) == count, f"Missing outputs in {group}")
            for table in rebuilt:
                pd.testing.assert_frame_equal(
                    pd.read_csv(table),
                    pd.read_csv(DATA / group / table.name),
                    check_exact=False,
                    rtol=0,
                    atol=1e-13,
                    obj=table.name,
                )
    print("Reproduced 7 original and 6 control tables from the deposited CSVs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--statistics",
        action="store_true",
        help="Recompute tables with the statistical dependencies",
    )
    args = parser.parse_args()
    verify_checksums(DATA)
    parent = records(DATA / "metrics/runs.csv")
    read_runs(parent, check())
    extra = check_rows(records(DATA / "controls/control_runs.csv"), control_jobs())
    count = check_cpu(parent + extra, records(DATA / "audit/cpu_all.csv"))
    print(
        f"Verified 10 partitions, {len(parent)} initial fits, {len(extra)} controls and CPU audit records for {count:,} predictions.",
        flush=True,
    )
    if args.statistics:
        replay_tables()


if __name__ == "__main__":
    main()
