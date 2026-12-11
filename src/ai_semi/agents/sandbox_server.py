"""Runs inside the sandbox jail: one JSON request per stdin line, each in a forked
child with CPU and memory limits. Sees only /data (read-only snapshot), /agentlib and
the venv. Never imported by the package; started by :class:`Sandbox`.

Each call is seeded, and its reply also carries what the run keeps: the
whole stdout, stderr and traceback, wall and CPU time, and the ``/tmp`` files as they
stood before it and as it left them (sha256, each file's bytes sent once). A rerun
first puts ``/tmp`` back as it stood (``restore``). The reply names the views the code
read, so only those are kept (whole snapshots filled the disk)."""

import base64
import contextlib
import hashlib
import importlib
import io
import json
import os
import pickle
import random
import resource
import select
import signal
import stat
import sys
import time
import traceback
import types

import numpy as np
import pandas as pd

sys.path.insert(0, "/agentlib")
from helpers import (  # noqa: E402
    TRACE_SENSORS,
    TRACE_STEPS,
    compare,
    configure_traces,
    decode_wafer_map,
    load_traces,
    refresh_trace_index,
)

DATA, TMP = "/data", "/tmp"
MAX_OUT_CHARS = 4000
SCALAR = "value(frame) returned one number; it must return one number per row ({n})"
UNLOADABLE = "the fitted model could not be loaded on the VM"
SENT: set[str] = set()  # /tmp files whose bytes this server already sent
HASHES: dict[tuple, str] = {}  # (path, mtime_ns, size) -> sha256
KEPT_FILE_BYTES = 64 * 2**20  # larger /tmp files are listed, not kept


VIEWS_FILE = "_views.json"  # a rerun's: the kept call's view names, and the unkept


class NotKept:
    """A rerun's stand-in for a view the kept call never read, so never kept."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __getattr__(self, attr: str):
        raise LookupError(f"table {self.name!r} was not read by the kept call")

    def __repr__(self) -> str:
        return f"<table {self.name!r}: not kept>"


class Tables(dict):
    """The views by name, noting each one the code reads (``read``). Names alone
    (``in``, ``len``, iteration) read none; a whole-dict read notes them all."""

    def __init__(self, frames: dict) -> None:
        super().__init__(frames)
        self.read: set[str] = set()

    def _all(self) -> "Tables":
        self.read.update(dict.keys(self))
        return self

    def __getitem__(self, name):
        self.read.add(name)
        return dict.__getitem__(self, name)

    def get(self, name, default=None):
        self.read.add(name)
        return dict.get(self, name, default)

    def pop(self, name, *default):
        self.read.add(name)
        return dict.pop(self, name, *default)

    def setdefault(self, name, default=None):
        self.read.add(name)
        return dict.setdefault(self, name, default)

    def __iter__(self):  # also sends dict(tables) and {**tables} through __getitem__
        return dict.__iter__(self)

    def values(self):
        return dict.values(self._all())

    def items(self):
        return dict.items(self._all())

    def copy(self) -> dict:
        return dict.copy(self._all())

    def popitem(self):
        return dict.popitem(self._all())

    def __or__(self, other):
        return dict.__or__(self._all(), other)

    def __ror__(self, other):
        return dict.__ror__(self._all(), other)

    def __repr__(self) -> str:
        return dict.__repr__(self._all())

    def __reduce__(self):  # a copy or pickle is a plain dict of every view
        return (dict, (dict(self.items()),))


def tables() -> Tables:
    """The released tables of the snapshot, by name. A rerun names the kept call's
    views in its order, and each one it never read stands in (:class:`NotKept`)."""
    names, absent, given = None, set(), os.path.join(DATA, VIEWS_FILE)
    if os.path.exists(given):
        with open(given) as handle:
            views = json.load(handle)
        names, absent = views["names"], set(views["not_kept"])
    if names is None:  # a run's own snapshot, or an older record's rerun
        files = os.listdir(DATA)
        names = [f[:-4] for f in files if f.endswith(".pkl") and not f.startswith("_")]
    return Tables(
        {
            n: NotKept(n) if n in absent else pd.read_pickle(f"{DATA}/{n}.pkl")
            for n in names
        }
    )


def load_state(text: str):
    """A model claim's state: ``torch.save`` output (a zip, from a GPU fit; loaded on
    this CPU) or a pickle (fitted here)."""
    raw = base64.b64decode(text)
    if raw[:2] == b"PK":
        import torch

        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    return pickle.loads(raw)


def _learned(obj, depth: int = 2) -> str | None:
    """The class of a fitted scikit-learn estimator, torch module or state dict in a
    state (looked for ``depth`` containers deep), or None."""
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(obj, torch.nn.Module):
        layers = sum(1 for m in obj.modules() if list(m.parameters(recurse=False)))
        return f"torch {type(obj).__name__} ({layers} layer{'s' * (layers != 1)})"
    tensors = isinstance(obj, dict) and obj and torch is not None
    if tensors and all(isinstance(v, torch.Tensor) for v in obj.values()):
        return f"torch state dict ({len(obj)} tensors)"
    if "sklearn" in sys.modules:
        from sklearn.base import BaseEstimator
        from sklearn.utils.validation import check_is_fitted

        if isinstance(obj, BaseEstimator):
            try:
                check_is_fitted(obj)
            except Exception:  # never fitted: not a learned model
                return None
            parts = type(obj).__module__.split(".")  # sklearn.linear_model._ridge
            public = [p for p in parts if not p.startswith("_")]
            return ".".join([*public, type(obj).__name__])
    if isinstance(obj, dict):
        inside = list(obj.values())
    elif isinstance(obj, list | tuple):
        inside = list(obj)
    elif type(obj).__module__ == "agent":  # the code's own class around a model
        inside = list(getattr(obj, "__dict__", {}).values())
    else:
        return None
    found = (_learned(item, depth - 1) for item in inside[:50]) if depth else ()
    return next((name for name in found if name), None)


def model_kind(state) -> dict:
    """What a fit returned: a learned model, named by class, or a
    statistic (anything else: numbers, arrays, dicts of them)."""
    name = _learned(state)
    return {"kind": "learned" if name else "statistic", "class": name}


def seed_all(seed: int) -> None:
    """Seed Python's random, numpy and (when loaded) torch for one call."""
    random.seed(seed)
    np.random.seed(seed)
    if "torch" in sys.modules:  # the CPU generator only: no CUDA in the jail
        sys.modules["torch"].default_generator.manual_seed(seed)


def child(request: dict, fd: int) -> None:
    """Run the code; write stdout, an error, and derived values to the pipe ``fd``."""
    limits = {  # memory: room past the server's own imports (torch maps ~3 GB)
        resource.RLIMIT_AS: request["base_bytes"] + request["mem_bytes"],
        resource.RLIMIT_CPU: request["cpu_s"],
    }
    for kind, value in limits.items():
        resource.setrlimit(kind, (value, value))
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)  # fd 1 is the reply pipe: keep out
    out, err, result, views = io.StringIO(), io.StringIO(), {}, None
    try:
        if request.get("seed") is not None:
            seed_all(request["seed"])
        sys.modules["agent"] = agent = types.ModuleType("agent")  # its classes pickle
        configure_traces(request.get("trace_dirs") or (), request.get("trace_cutoff_h"))
        scope, state = vars(agent), request.get("state", "")  # a model: base64 pickle
        scope.update(
            tables=(views := tables()),
            compare=compare,
            np=np,
            pd=pd,
            load_traces=load_traces,
            TRACE_SENSORS=TRACE_SENSORS,
            TRACE_STEPS=TRACE_STEPS,
        )
        scope["decode_wafer_map"] = decode_wafer_map
        scope["saved_state"] = lambda: load_state(request["state"])  # a past model
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            exec(compile(request["code"], "<agent>", "exec"), scope)
            if request.get("fit") and callable(scope.get("fit")):  # once, at claim time
                fitted = scope["fit"](scope["tables"])
                result["model"] = model_kind(fitted)
                fitted = pickle.dumps(fitted)
                result["state"] = state = base64.b64encode(fitted).decode()
            if request.get("frame"):
                frame = pd.read_pickle(os.path.join(DATA, request["frame"]))
                try:
                    model = (load_state(state),) if state else ()
                except Exception as error:  # e.g. another library version
                    result["why"] = f"{UNLOADABLE}: {type(error).__name__}: {error}"
                    raise
                result |= {"model": model_kind(model[0])} if model else {}
                got = scope["value"](frame, *model)
                if np.ndim(got) == 0:  # broadcast, it would be a constant column
                    raise ValueError(SCALAR.format(n=len(frame)))
                values = pd.Series(got, index=frame.index, dtype=float)
                result["values"] = [v if np.isfinite(v) else None for v in values]
    except BaseException:  # agent code: report everything, never crash the server
        result["error"] = traceback.format_exc(limit=3)[-1500:]
        result["error_all"] = traceback.format_exc()
    if views is not None:  # its views in order, and those its code read
        result["views"], result["read"] = list(views), sorted(views.read)
    result["stdout"], result["stdout_all"] = (
        out.getvalue()[-MAX_OUT_CHARS:],
        out.getvalue(),
    )
    result["stderr"] = err.getvalue()
    with os.fdopen(fd, "w") as pipe:
        json.dump(result, pipe)


def tmp_files(skipped: dict[str, str]) -> dict[str, str]:
    """The jail's ``/tmp`` files now: path to sha256 (unchanged files not re-read);
    each one too big or unreadable goes in ``skipped`` with why, never kept."""
    found = {}
    for root, _, names in os.walk(TMP):
        for name in names:
            path = os.path.join(root, name)
            try:
                info = os.lstat(path)
                if not stat.S_ISREG(info.st_mode):
                    continue
                if info.st_size > KEPT_FILE_BYTES:  # e.g. a sparse memmap's file
                    size = f"{info.st_size} bytes, over the {KEPT_FILE_BYTES}-byte cap"
                    skipped[path] = f"not kept: {size}"
                    continue
                stamp = (path, info.st_mtime_ns, info.st_size)
                if stamp not in HASHES:
                    digest = hashlib.sha256()
                    with open(path, "rb") as handle:
                        for chunk in iter(lambda: handle.read(1 << 20), b""):
                            digest.update(chunk)
                    HASHES[stamp] = digest.hexdigest()
                found[path] = HASHES[stamp]
            except OSError as error:  # gone, or the server may not read it
                skipped[path] = f"not kept: {type(error).__name__}: {error}"
    return found


def restore(wanted: dict[str, str]) -> None:
    """A rerun: make ``/tmp`` hold exactly ``wanted`` (path to a file under /data)."""
    gone: dict[str, str] = {}
    for path in (set(tmp_files(gone)) | set(gone)) - set(wanted):
        os.unlink(path)
    for path, source in wanted.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(os.path.join(DATA, source), "rb") as src, open(path, "wb") as dst:
            dst.write(src.read())


def kept_files(before: dict[str, str], after: dict[str, str], skipped: dict) -> dict:
    """``/tmp`` before and after a call, the bytes of files not sent before, and the
    files not kept (so the server never dies of one)."""
    written = {p: sha for p, sha in after.items() if before.get(p) != sha}
    blobs = {}
    for path, sha in {**before, **after}.items():
        if sha in SENT:
            continue
        try:
            with open(path, "rb") as handle:
                data = handle.read(KEPT_FILE_BYTES + 1)
        except OSError as error:
            skipped[path] = f"not kept: {type(error).__name__}: {error}"
            continue
        if hashlib.sha256(data).hexdigest() != sha:  # changed since it was hashed
            skipped[path] = "not kept: it changed while the call ended"
            continue
        blobs[sha] = base64.b64encode(data).decode()
        SENT.add(sha)
    out = {"tmp_before": before, "tmp_written": written, "blobs": blobs}
    return out | {"tmp_not_kept": skipped, "kept_file_bytes": KEPT_FILE_BYTES}


def serve(request: dict) -> dict:
    """Fork a child for one request; read its reply until done or the wall limit."""
    if request.get("restore") is not None:
        restore(request["restore"])
    refresh_trace_index(request.get("trace_dirs") or ())
    skipped: dict[str, str] = {}
    before, start = tmp_files(skipped), time.monotonic()
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read)
        try:
            child(request, write)
        finally:
            os._exit(0)
    os.close(write)
    chunks, deadline = [], time.monotonic() + request["wall_s"]
    while True:
        ready, _, _ = select.select([read], [], [], max(deadline - time.monotonic(), 0))
        chunk = os.read(read, 1 << 16) if ready else b""
        if not ready:
            os.kill(pid, signal.SIGKILL)
        if not chunk:
            break
        chunks.append(chunk)
    os.close(read)
    usage = os.wait4(pid, 0)[2]
    timing = {"wall_s": round(time.monotonic() - start, 3)}
    timing["cpu_s"] = round(usage.ru_utime + usage.ru_stime, 3)
    try:
        reply = json.loads(b"".join(chunks))
    except ValueError:
        reply = {"error": f"no result: killed or over {request['wall_s']} s"}
    return reply | timing | kept_files(before, tmp_files(skipped), skipped)


def address_space() -> int:
    """This process's mapped address space (``VmSize``), bytes."""
    with open("/proc/self/status") as status:
        return int(next(s for s in status if s.startswith("VmSize:")).split()[1]) << 10


def main() -> None:
    for name in sys.argv[1:]:  # model claims: torch and sklearn, once per server
        importlib.import_module(name)
    base = address_space()
    for line in sys.stdin:
        print(json.dumps(serve(json.loads(line) | {"base_bytes": base})), flush=True)


if __name__ == "__main__":
    main()
