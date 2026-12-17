#!/usr/bin/env bash
# Foreground entry point for Linux/macOS. Use tmux when connected by SSH.
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON:-python3}"
out="${OUTPUT_DIR:-$PWD/runs}"
backup="${BACKUP_DIR:-$PWD/mirror}"
mode="${1:-plan}"
if (( $# > 0 )); then shift; fi
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export MPLBACKEND=Agg
export OMP_NUM_THREADS=3
case "$mode" in
    plan) exec "$py" study.py plan --profile formal --output "$out" ;;
    check|pilot|formal)
        exec "$py" study.py run --profile "$mode" --output "$out" --backup "$backup" "$@" ;;
    status|verify|report|restore)
        exec "$py" study.py "$mode" --output "$out" --backup "$backup" "$@" ;;
    *) echo 'Use plan, check, pilot, formal, status, verify, report or restore.' >&2; exit 2 ;;
esac
