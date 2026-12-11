"""A model claim's fit, run on the Colab runtime for the VM (``gpu_fit``).

The token proxy (``colab_proxy.py``, path ``/fit``) runs this file once per job, with
the job JSON on stdin: the agent's code and the released views it may read (parquet,
base64; see ``ai_semi.agents.gpu.payload``). It runs ``fit(tables)`` once and prints
one JSON line last: the state, base64 (``torch.save`` when the code used torch, so the
VM's jail can load CUDA tensors on its CPU; else a pickle), or the error. The code sees
what the jail gives it: ``tables``, ``compare``, ``decode_wafer_map``, ``np`` and ``pd``
(``helpers.py``, uploaded beside this file by ``colab_llm.sh``).

The VM's numpy, pandas, scipy and scikit-learn come first, from the site
folder that ``vm_site.txt`` names (``gpu.PIN`` installs it); a ``probe`` job imports
them and names their ``__version__``. A fit is seeded, and its reply also carries the
whole stdout, stderr and traceback and the versions of the modules it imported. Old
clients send only code, tables and wall_s.
"""

import base64
import contextlib
import hashlib
import importlib
import io
import json
import os
import pickle
import random
import shutil
import sys
import time
import traceback
import types

HOME = os.environ.get("FIT_HOME", "/content")
if os.path.exists(os.path.join(HOME, "vm_site.txt")):  # before numpy is imported
    with open(os.path.join(HOME, "vm_site.txt")) as named:
        sys.path.insert(0, named.read().strip())


MODULES = {"scikit-learn": "sklearn"}  # a package's module, where the names differ


def versions(names: list[str], load: bool = False) -> dict[str, str]:
    """``__version__`` of each package's module as loaded: imported here with ``load``
    (a probe), else as the job imported it ("not imported" if it didn't)."""
    out = {}
    for name in names:
        module = MODULES.get(name, name)
        try:
            loaded = (
                importlib.import_module(module) if load else sys.modules.get(module)
            )
        except ImportError:
            loaded = None
        gone = "missing" if load else "not imported"
        out[name] = str(getattr(loaded, "__version__", gone)) if loaded else gone
    return out


JOB = json.load(sys.stdin) if __name__ == "__main__" else {}
if JOB.get("probe"):  # the modules a fit would load, from the same path
    print("\n" + json.dumps({"versions": versions(JOB["probe"], True)}), flush=True)
    sys.exit(0)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.environ.get("FIT_HELPERS") or os.path.dirname(__file__))
from helpers import (  # noqa: E402
    TRACE_SENSORS,
    TRACE_STEPS,
    compare,
    configure_traces,
    decode_wafer_map,
    load_traces,
)

MAX_OUT_CHARS = 4000
TRACE_BYTES = 100 * 5 * 4


def _sync_traces(spec: dict | None) -> tuple[list[str], float | None] | None:
    """Apply incremental trace updates into ``HOME/trace_cache``; None on mismatch."""
    if not spec:
        return [], None
    cache = os.path.join(HOME, "trace_cache")
    dirs: list[str] = []
    for seg in spec.get("segments", ()):
        folder = os.path.join(cache, seg["tag"])
        os.makedirs(folder, exist_ok=True)
        idx_p, f32_p = (
            os.path.join(folder, "index.jsonl"),
            os.path.join(folder, "traces.f32"),
        )
        lines = (
            open(idx_p, "rb").read().split(b"\n")[:-1] if os.path.isfile(idx_p) else []
        )
        f32_rows = os.path.getsize(f32_p) // TRACE_BYTES if os.path.isfile(f32_p) else 0
        have = min(len(lines), f32_rows)
        from_r, to_r = int(seg["from_row"]), int(seg["to_row"])
        if have < from_r:
            return None
        if to_r > from_r:
            with open(idx_p, "wb") as h:
                if from_r:
                    h.write(b"\n".join(lines[:from_r]) + b"\n")
                h.write(seg["index"].encode())
            mode = "r+b" if os.path.isfile(f32_p) else "wb"
            with open(f32_p, mode) as h:
                h.truncate(from_r * TRACE_BYTES)
                h.seek(from_r * TRACE_BYTES)
                h.write(base64.b64decode(seg["f32_b64"]))
        if not os.path.isfile(f32_p) or os.path.getsize(f32_p) < to_r * TRACE_BYTES:
            return None
        with open(f32_p, "rb") as h:
            got_sha = hashlib.sha256(h.read(to_r * TRACE_BYTES)).hexdigest()
        if got_sha != seg["sha256"]:
            shutil.rmtree(folder, ignore_errors=True)
            return None
        dirs.append(folder)
    return dirs, float(spec["cutoff_h"])


def seed_all(seed: int, code: str) -> None:
    """Seed Python's random, numpy and, if the code uses it, torch (and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    if "torch" in code:
        import torch

        torch.manual_seed(seed)


def run(job: dict) -> dict:
    """Fit once: ``state`` (base64) or ``error``, then ``stdout`` and ``fit_s``."""
    if job.get("probe"):
        return {"versions": versions(job["probe"], True), "trace_sync": True}
    synced = _sync_traces(job.get("traces"))
    if synced is None:
        return {"trace_resync": True}
    out, err, reply, start = io.StringIO(), io.StringIO(), {}, time.monotonic()
    try:
        configure_traces(*synced)
        if job.get("seed") is not None:
            seed_all(job["seed"], job["code"])
        sys.modules["agent"] = agent = types.ModuleType("agent")  # its classes pickle
        tables = {
            name: pd.read_parquet(io.BytesIO(base64.b64decode(data)))
            for name, data in job["tables"].items()
        }
        scope = vars(agent)
        scope.update(
            tables=tables,
            compare=compare,
            np=np,
            pd=pd,
            load_traces=load_traces,
            TRACE_SENSORS=TRACE_SENSORS,
            TRACE_STEPS=TRACE_STEPS,
        )
        scope["decode_wafer_map"] = decode_wafer_map
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            exec(compile(job["code"], "<agent>", "exec"), scope)
            state = scope["fit"](tables)
        buffer = io.BytesIO()
        if "torch" in sys.modules:  # CUDA tensors: the jail loads them on its CPU
            sys.modules["torch"].save(state, buffer)
        else:
            pickle.dump(state, buffer)
        reply["state"] = base64.b64encode(buffer.getvalue()).decode()
    except BaseException:  # agent code: report everything as this job's error
        reply["error"] = traceback.format_exc(limit=3)[-1500:]
        reply["error_all"] = traceback.format_exc()
    reply["stdout"], reply["stdout_all"] = (
        out.getvalue()[-MAX_OUT_CHARS:],
        out.getvalue(),
    )
    reply["stderr"], reply["versions"] = (
        err.getvalue(),
        versions(job.get("versions_of", [])),
    )
    reply["fit_s"] = round(time.monotonic() - start, 1)
    return reply


if __name__ == "__main__":
    print("\n" + json.dumps(run(JOB)), flush=True)
