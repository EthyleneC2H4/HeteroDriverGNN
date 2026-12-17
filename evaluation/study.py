"""One-command plan, run, resume, restore, verify, and report."""

import argparse
import csv
import io
import json
import os
import signal
import sys
import traceback
from pathlib import Path

from design import ROOT, encoded, protocol, require, validate
from vault import Vault, atomic, inspect


def grid(p):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(p["jobs"][0]))
    writer.writeheader()
    writer.writerows(p["jobs"])
    return buf.getvalue().encode()


def export(p, root):
    path = root / "protocol.json"
    if path.exists():
        require(json.loads(path.read_bytes()) == p, "Output belongs to another protocol")
    atomic(path, encoded(p))
    atomic(root / "jobs.csv", grid(p))


def status(root, p, complete=False):
    require(json.loads((root / "protocol.json").read_bytes()) == p, "protocol mismatch")
    valid = 0
    count = 0
    secs = 0
    for j in p["jobs"]:
        path = root / "done" / (j["key"] + ".zip")
        if path.exists():
            meta, _ = inspect(path.read_bytes(), j, p["id"], True)
            valid += 1
            secs += meta["elapsed_seconds"]
        elif list((root / "checkpoints").glob(j["key"] + ".*.zip")):
            count += 1
    print(
        f"{p['profile']}: {valid}/{len(p['jobs'])} verified results, {count} unfinished with checkpoint, {secs/3600:.3f} recorded training hours"
    )
    if complete:
        require(valid == len(p["jobs"]), "incomplete run")
        from sync import check_report

        check_report(root, p)
        print("Verified summary and source hashes.")
    return valid


def check_environment(v, env):
    # Equipment may be replaced. Keep the software stack and CPU/CUDA backend fixed.
    fields = ("device", "torch", "pyg", "numpy", "threads", "cuda", "python")
    for j in v.plan["jobs"]:
        path = v.path(j)
        if path.exists():
            prior = inspect(path.read_bytes(), j, v.id, True)[0]["env"]
            require(
                all(prior.get(k) == env.get(k) for k in fields),
                f"environment changed since {j['key']}: restore the recorded dependency versions",
            )
            return


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["plan", "run", "restore", "status", "verify", "report"])
    ap.add_argument("--profile", choices=["formal", "pilot", "check"], default="formal")
    ap.add_argument("--output", type=Path, default=ROOT / "runs")
    ap.add_argument("--backup", type=Path)
    ap.add_argument("--device", choices=["cuda", "cpu"])
    ap.add_argument(
        "--every", type=int, default=25, help="snapshot interval in completed optimizer steps"
    )
    ap.add_argument("--limit", type=int, help="complete at most this many unfinished jobs")
    ap.add_argument(
        "--pause-after",
        type=int,
        help="interrupt the next job after N updates, for recovery drills",
    )
    ap.add_argument(
        "--method",
        choices=["baseline", "gate", "attention", "dropedge", "graphmae", "focal", "emgnn"],
    )
    ap.add_argument("--key", help="run a single grid key")
    args = ap.parse_args(argv)
    for n in (args.limit, args.pause_after, args.every):
        require(n is None or n > 0, "use positive counts")
    p = protocol(args.profile)
    root = args.output.resolve() / args.profile
    if args.command == "plan":
        validate()
        export(p, root)
        print(len(p["jobs"]), "jobs | verified data and splits | protocol", p["id"])
        return 0
    if args.command in ("verify", "status"):
        status(root, p, args.command == "verify")
        return 0
    if args.command == "report":
        import analysis

        analysis.report(root)
        return 0
    require(args.backup is not None, "Specify an independent --backup directory")
    backup = args.backup.resolve() / args.profile
    if args.command == "restore":
        require((backup / "protocol.json").exists(), "backup not found")
        require(
            json.loads((backup / "protocol.json").read_bytes()) == p, "different backup protocol"
        )
        from sync import pull

        pull(str(backup), root)
        status(root, p)
        return 0
    device = args.device or ("cpu" if args.profile == "check" else "cuda")
    require(
        args.profile != "formal" or not args.pause_after,
        "use a diagnostic profile for recovery drills",
    )
    chosen = [
        j
        for j in p["jobs"]
        if (not args.method or j["method"] == args.method)
        and (not args.key or j["key"] == args.key)
    ]
    require(chosen, "no job matches selection")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    import train

    if device == "cuda":
        require(
            torch.cuda.is_available(),
            "CUDA unavailable. Use --profile check for the CPU smoke test.",
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    splits, known = validate()
    train.stop_requested = False
    for sig in [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]:
        signal.signal(sig, train.stop)
    with Vault(root, backup, p) as v:
        for dst in v.roots:
            export(p, dst)
        todo = [j for j in chosen if not v.completed(j)]
        print(len(todo), "pending of", len(chosen), "selected |", device, flush=True)
        if todo:
            check_environment(v, train.environment(device))
            info = train.load_graph(device, known)
        for i, j in enumerate(todo[: args.limit], 1):
            if train.stop_requested:
                return 75
            print(f"[{i}/{len(todo[:args.limit])}] {j['key']}", flush=True)
            try:
                train.execute(v, j, info, splits[j["split"]], device, args.every, args.pause_after)
            except InterruptedError as exc:
                if not (train.stop_requested or args.pause_after):
                    raise
                v.record("paused", key=j["key"])
                print(str(exc), flush=True)
                return 75
            except Exception:
                v.record("failed", key=j["key"], detail=traceback.format_exc())
                raise
        if status(root, p) == len(p["jobs"]):
            import analysis

            analysis.report(root)
            from sync import check_report

            for name in check_report(root, p):
                atomic(backup / "report" / name, (root / "report" / name).read_bytes())
            check_report(backup, p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
