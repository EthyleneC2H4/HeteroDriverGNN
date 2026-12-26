"""Immutable extension to the archived experiment. The parent files are untouched."""

from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parent
EVAL = ROOT.parent / "evaluation"
sys.path.insert(0, str(EVAL))
from design import require, sha, digest, encoded, protocol, MANIFEST

EXPECTED = "d78e1c58721ecbae570bf24b6b7f688337184288c3986f98b1fdd501dc776814"
ARMS = ("matched", "static")
COUNTS = {"matched": 49864, "static": 25288}


def make(profile):
    require(profile in ("formal", "pilot", "check"), "bad control profile")
    parent = protocol("formal")
    require(
        parent["id"] == EXPECTED
        and parent == json.loads((EVAL / "plan/protocol.json").read_bytes()),
        "source experiment mismatch",
    )
    settings = dict(parent["settings"])
    if profile != "formal":
        settings.update(
            epochs=(8 if profile == "pilot" else 1), patience=(8 if profile == "pilot" else 1)
        )
    jobs = []
    for g in parent["jobs"]:
        if g["method"] != "gate":
            continue
        for m in ARMS:
            jobs.append(dict(g, method=m, key=g["key"].removesuffix("gate") + m))
        if profile != "formal":
            break
    require(len(jobs) == (60 if profile == "formal" else 2), "wrong grid")
    code = {
        name: digest(ROOT / name)
        for name in (
            "control_protocol.py",
            "control_models.py",
            "launch.py",
            "report.py",
            "PROTOCOL.md",
        )
    }
    p = dict(
        format=1,
        profile=profile,
        manifest=MANIFEST,
        parent=EXPECTED,
        parent_code=parent["code"],
        code=code,
        settings=settings,
        trainable=COUNTS,
        jobs=jobs,
    )
    return dict(p, id=sha(encoded(p)))
