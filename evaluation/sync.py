"""Pull a verified copy to a different machine. Only the receiver needs SSH access."""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from design import encoded, require, sha
from vault import atomic, inspect, lock


def transfer(source, stage):
    if ":" in source:
        require(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*:/[A-Za-z0-9_./-]+", source),
            "use SSH alias:/absolute/path",
        )
        ssh = "ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3"
        cmd = [
            "rsync",
            "-rtc",
            "--timeout=150",
            "-e",
            ssh,
            "--include=protocol.json",
            "--include=jobs.csv",
            "--include=events.jsonl",
            "--include=done/",
            "--include=checkpoints/",
            "--include=report/",
            "--include=*.zip",
            "--include=report/*",
            "--exclude=*",
            source.rstrip("/") + "/",
            str(stage) + "/",
        ]
        rc = subprocess.run(cmd, timeout=900, check=False).returncode
        if rc not in (0, 24):
            raise RuntimeError(f"rsync failed: {rc}")
        return stage
    return Path(source).resolve()


def check_report(root, plan):
    report = root / "report"
    audit = json.loads((report / "audit.json").read_bytes())
    require(audit["protocol"] == plan["id"], "wrong report protocol")
    require(set(audit["sources"]) == {j["key"] for j in plan["jobs"]}, "incorrect input list")
    for k, digest in audit["sources"].items():
        require(
            sha((root / "done" / (k + ".zip")).read_bytes()) == digest,
            "report source changed: " + k,
        )
    require("runs.csv" in audit["reports"], "absent scores")
    for k, digest in audit["reports"].items():
        require(re.fullmatch(r"[a-z0-9_]+[.](csv|pdf|eps)", k), "invalid report name")
        require(sha((report / k).read_bytes()) == digest, "report checksum: " + k)
    return list(audit["reports"]) + ["audit.json"]


def pull(source, dest):
    dest = Path(dest).resolve()
    require(":" in source or Path(source).resolve() != dest, "same source and destination")
    with lock(dest):
        stage = dest / ".incoming"
        stage.mkdir(exist_ok=True)
        src = transfer(source, stage)
        prot = (src / "protocol.json").read_bytes()
        p = json.loads(prot)
        require(
            sha(encoded({k: v for k, v in p.items() if k != "id"})) == p["id"],
            "invalid protocol ID",
        )
        if (dest / "protocol.json").exists():
            require((dest / "protocol.json").read_bytes() == prot, "different study at destination")
        else:
            atomic(dest / "protocol.json", prot)
        count = 0
        for j in p["jobs"]:
            key = j["key"]
            require(re.fullmatch(r"[A-Za-z0-9_]+", key), "invalid run key")
            f = src / "done" / (key + ".zip")
            out = dest / "done" / f.name
            if f.exists():
                data = f.read_bytes()
                inspect(data, j, p["id"], True)
                if out.exists() and out.read_bytes() != data:
                    try:
                        inspect(out.read_bytes(), j, p["id"], True)
                    except ValueError:
                        pass
                    else:
                        raise ValueError(f"conflicting valid results {key}")
                if not out.exists() or out.read_bytes() != data:
                    atomic(out, data)
            if out.exists():
                inspect(out.read_bytes(), j, p["id"], True)
                count += 1
                for old in (dest / "checkpoints").glob(key + ".*.zip"):
                    old.unlink()
                continue
            for snap in (src / "checkpoints").glob(key + ".*.zip"):
                try:
                    raw = snap.read_bytes()
                except FileNotFoundError:
                    continue
                meta, _ = inspect(raw, j, p["id"], False)
                target = dest / "checkpoints" / snap.name
                if target.exists():
                    try:
                        prev = inspect(target.read_bytes(), j, p["id"], False)[0]["seq"]
                    except ValueError:
                        prev = -1
                    if prev >= meta["seq"]:
                        continue
                atomic(target, raw)
        for name in ("jobs.csv", "events.jsonl"):
            if (src / name).is_file():
                atomic(dest / name, (src / name).read_bytes())
        if count == len(p["jobs"]) and (src / "report/audit.json").exists():
            for name in check_report(src, p):
                atomic(dest / "report" / name, (src / "report" / name).read_bytes())
            check_report(dest, p)
        atomic(
            dest / "last_pull.json",
            encoded(dict(verified=count, total=len(p["jobs"]), time=time.time())),
        )
        return count, len(p["jobs"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "source", help="SSH alias:/backup/formal or local mirror folder including profile"
    )
    ap.add_argument("dest", type=Path)
    ap.add_argument(
        "--watch", type=int, metavar="SECONDS", help="retry during outages and stop after all jobs"
    )
    a = ap.parse_args()
    require(a.watch is None or a.watch >= 10, "use at least 10 seconds")
    while True:
        try:
            n, total = pull(a.source, a.dest)
            print(time.strftime("%Y-%m-%d %H:%M:%S"), f"verified {n}/{total}", flush=True)
            if not a.watch or (n == total and (a.dest / "report/audit.json").exists()):
                break
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
            if not a.watch:
                raise
            print("Transfer unavailable, will retry:", e, file=sys.stderr, flush=True)
        time.sleep(a.watch)
