"""Run both arms from the archived inputs without modifying the seven-arm evaluation."""

import argparse, os, sys, signal, traceback, json
from pathlib import Path
from control_protocol import make, ROOT, ARMS
from design import validate, require
from study import export, status, check_environment
from vault import atomic, Vault
from sync import check_report, pull


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plan", "run", "verify", "status", "restore", "report"])
    ap.add_argument("--profile", choices=["check", "pilot", "formal"], required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--backup", type=Path)
    ap.add_argument("--pause-after", type=int)
    ap.add_argument("--every", type=int, default=25)
    args = ap.parse_args()
    require(
        args.every >= 1
        and (args.pause_after is None or (args.pause_after >= 1 and args.profile != "formal")),
        "bad snapshot options",
    )
    p = make(args.profile)
    root = args.output.resolve() / args.profile
    if args.action == "plan":
        validate()
        export(p, root)
        print(args.profile, len(p["jobs"]), p["id"])
        return 0
    if args.action in ("verify", "status"):
        status(root, p, args.action == "verify")
        return 0
    if args.action == "report":
        from report import summarize

        summarize(root, p)
        check_report(root, p)
        return 0
    require(args.backup, "separate backup required")
    backup = args.backup.resolve() / args.profile
    if args.action == "restore":
        require(json.loads((backup / "protocol.json").read_bytes()) == p, "wrong backup protocol")
        pull(str(backup), root)
        status(root, p)
        return 0
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch, train
    from control_models import run_training

    device = args.device
    if device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    splits, known = validate()
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, train.stop)
    with Vault(root, backup, p) as v:
        for d in v.roots:
            export(p, d)
        todo = [j for j in p["jobs"] if not v.completed(j)]
        print(len(todo), "jobs outstanding", flush=True)
        if todo:
            check_environment(v, train.environment(device))
            info = train.load_graph(device, known)
        for n, j in enumerate(todo, 1):
            if train.stop_requested:
                return 75
            print(f"[{n}/{len(todo)}] {j['key']}", flush=True)
            try:
                run_training(v, j, info, splits[j["split"]], device, args.every, args.pause_after)
            except InterruptedError:
                v.record("paused", key=j["key"])
                return 75
            except Exception:
                v.record("failed", key=j["key"], detail=traceback.format_exc())
                raise
        require(status(root, p) == len(p["jobs"]), "unfinished jobs")
        from report import summarize

        summarize(root, p)
        for name in check_report(root, p):
            atomic(backup / "report" / name, (root / "report" / name).read_bytes())
        check_report(backup, p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
