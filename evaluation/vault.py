"""Atomic per-task files. A verified completed result takes precedence over any checkpoint."""

import contextlib
import fcntl
import io
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path

from design import encoded, require, sha


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".write-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        if os.name == "posix":
            d = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(d)
            finally:
                os.close(d)
    finally:
        Path(tmp).unlink(missing_ok=True)


def pack(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for k, v in files.items():
            z.writestr(k, v)
        z.writestr("SHA256.json", encoded({k: sha(v) for k, v in files.items()}))
    return b.getvalue()


def unpack(data):
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            files = {n: z.read(n) for n in z.namelist()}
            require(len(files) == len(z.namelist()), "duplicate ZIP entry")
        expected = json.loads(files.pop("SHA256.json"))
        require(expected == {k: sha(v) for k, v in files.items()}, "archive hash mismatch")
        return files
    except Exception as e:
        raise ValueError("corrupt archive") from e


def inspect(data, job, pid, done):
    files = unpack(data)
    need = (
        {"best.pt", "history.csv", "predictions.csv", "meta.json"}
        if done
        else {"state.pt", "meta.json"}
    )
    require(set(files) == need, "incomplete payload")
    meta = json.loads(files["meta.json"])
    require(meta["job"] == job and meta["protocol"] == pid, "mismatched job or protocol")
    return meta, files


@contextlib.contextmanager
def lock(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Vault:
    def __init__(self, primary, mirror, protocol):
        self.roots = [Path(primary).resolve(), Path(mirror).resolve()]
        a, b = self.roots
        require(
            a != b and a not in b.parents and b not in a.parents,
            "choose separate output and backup",
        )
        self.plan = protocol
        self.id = protocol["id"]

    def __enter__(self):
        self.stack = contextlib.ExitStack()
        try:
            for root in sorted(self.roots):
                self.stack.enter_context(lock(root))
                p = root / "protocol.json"
                if p.exists():
                    require(
                        json.loads(p.read_bytes()) == self.plan,
                        "protocol changed, choose new output",
                    )
            for root in self.roots:
                atomic(root / "protocol.json", encoded(self.plan))
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *exc):
        self.stack.close()

    def path(self, j, mirror=False):
        return self.roots[int(mirror)] / "done" / (j["key"] + ".zip")

    def record(self, event, **fields):
        line = encoded(dict(timestamp=time.time(), event=event, **fields))
        for root in self.roots:
            with (root / "events.jsonl").open("ab") as f:
                f.write(line)

    def completed(self, j):
        paths = [self.path(j, m) for m in (False, True)]
        valid = {}
        for path in paths:
            if path.exists():
                data = path.read_bytes()
                try:
                    inspect(data, j, self.id, True)
                except ValueError:
                    continue
                valid[path] = data
        if not valid:
            require(not any(p.exists() for p in paths), "no valid result copy for " + j["key"])
            return False
        require(len(set(map(sha, valid.values()))) == 1, "conflicting valid results")
        for p in paths:
            if p not in valid:
                atomic(p, next(iter(valid.values())))
        return True

    def commit(self, j, files):
        data = pack(files)
        inspect(data, j, self.id, True)
        for m in (False, True):
            atomic(self.path(j, m), data)
        require(self.completed(j), "commit failed")
        for root in self.roots:
            for p in (root / "checkpoints").glob(j["key"] + ".*.zip"):
                p.unlink()
        self.record("completed", key=j["key"])

    def snapshot(self, j, seq, state):
        meta = dict(protocol=self.id, job=j, seq=seq)
        data = pack({"meta.json": encoded(meta), "state.pt": state})
        for root in self.roots:
            atomic(root / "checkpoints" / f"{j['key']}.{seq%2}.zip", data)

    def latest(self, j):
        choices = []
        found = False
        for root in self.roots:
            for f in (root / "checkpoints").glob(j["key"] + ".*.zip"):
                found = True
                try:
                    meta, files = inspect(f.read_bytes(), j, self.id, False)
                except ValueError:
                    continue
                choices.append((meta["seq"], files["state.pt"]))
        if not choices:
            require(not found, "No valid checkpoint, recover the external backup")
            return 0, None
        return max(choices, key=lambda z: z[0])
