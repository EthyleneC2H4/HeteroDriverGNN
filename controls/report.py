"""Verify the complete control grid before exposing the run-level summary."""

import json, csv, io, math
from control_protocol import make, COUNTS
from design import encoded, sha, require, validate
from analysis import score, as_csv
from vault import inspect, atomic


def summarize(root, p):
    require(
        p == json.loads((root / "protocol.json").read_bytes()) == make(p["profile"]),
        "report protocol",
    )
    require(
        {j["key"] for j in p["jobs"]} == {f.stem for f in (root / "done").glob("*.zip")},
        "incomplete or extra jobs",
    )
    splits, truth = validate()
    part = "test" if p["profile"] == "formal" else "validation"
    sources = {}
    rows = []
    for j in p["jobs"]:
        key = j["key"]
        raw = (root / "done" / (key + ".zip")).read_bytes()
        sources[key] = sha(raw)
        m, files = inspect(raw, j, p["id"], True)
        sp = splits[j["split"]]
        require(
            m["part"] == part
            and m["settings"] == p["settings"]
            and m["parameters"] == COUNTS[j["method"]]
            and m["pretrained_tensors"] == 0,
            "settings or parameters",
        )
        require(
            m["sizes"] == {k: len(sp[k]) for k in ["train", "validation", "test"]}, "wrong sizes"
        )

        def table(name):
            return list(csv.DictReader(io.StringIO(files[name].decode())))

        history = table("history.csv")
        require(
            len(history) == m["epochs"]
            and all(
                r["phase"] == "fit" and int(r["epoch"]) == n + 1 and math.isfinite(float(r["loss"]))
                for n, r in enumerate(history)
            ),
            "bad history",
        )
        values = [float(r["val_nll"]) for r in history]
        require(all(map(math.isfinite, values)), "nonfinite validation")
        best = min(values)
        require(
            values.index(best) + 1 == m["best_epoch"] and best == m["val_nll"],
            "wrong selected epoch",
        )
        require(
            len(history) <= p["settings"]["epochs"]
            and (
                len(history) == p["settings"]["epochs"]
                or len(history) - m["best_epoch"] == p["settings"]["patience"]
            ),
            "invalid stopping",
        )
        metrics = score(table("predictions.csv"), sp[part], truth)
        rows.append(
            dict(
                **j,
                profile=p["profile"],
                part=part,
                n_train=len(sp["train"]),
                n_test=len(sp["test"]),
                n_scored=len(sp[part]),
                **metrics,
                best_epoch=m["best_epoch"],
                epochs=m["epochs"],
                parameters=m["parameters"],
                seconds=m["elapsed_seconds"],
                peak_bytes=m["peak_bytes"],
                accelerator=m["env"]["accelerator"]
            )
        )
    path = root / "report"
    body = as_csv(rows)
    atomic(path / "runs.csv", body)
    atomic(
        path / "audit.json",
        encoded(
            dict(
                protocol=p["id"],
                profile=p["profile"],
                part=part,
                sources=sources,
                reports={"runs.csv": sha(body)},
            )
        ),
    )
    print(
        "Verified histories, assignment order and labels for", len(rows), part, "runs", flush=True
    )
