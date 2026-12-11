"""Model claims' fits on the Colab GPU (feature ``gpu_fit``).

Only ``fit`` runs there, through the token proxy's ``/fit`` path
(``scripts/colab_proxy.py``); scoring stays in the VM's jail. A job holds the code and
the views in the jail's own snapshot folder, as parquet, so sealed data has no path
out. A dead runtime or a timeout fails that one fit (counted as the tool's error) and
the run goes on. Each fit that returns a state costs ``[sandbox] gpu_fit_s`` on the fab
clock (tool time otherwise isn't charged).

The GPU is not started until it is needed: a fit that finds no runtime starts one
(``[sandbox] gpu_start``), off the fab clock; it stays up.

Before each fit the runtime's package versions are checked against the VM's
(``kept.CHECKED``). A runtime that differs, whoever started it, gets the VM's versions
in place through ``/fit`` itself (:data:`PIN`: a site folder of its own, then the new
fit job, each swapped in whole), so no fit in flight is touched; still differing, the
start fails.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import http.client
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from ai_semi.agents.kept import CHECKED, FIT, RECORDED, versions
from ai_semi.agents.sandbox import vm_split_fit
from ai_semi.config import LOCAL, ROOT
from ai_semi.traces import send_gpu_fit

STATISTIC = (  # what the agent reads when its fit is no learned model
    "This fit returned no fitted scikit-learn or torch model, so it ran as a "
    "statistic on the VM, not on the GPU."
)
NEEDS_GPU = re.compile(r"cuda|nvidia|no result: killed|MemoryError", re.I)  # VM can't
DOWN = (OSError, ValueError, KeyError, http.client.HTTPException)  # no runtime answers
MATCHED: set[str] = set()  # runtimes (url and token, hashed) whose versions matched
INSTALL = ["{python}", "-m", "pip", "install", "-q", "--no-input"]  # on the runtime
INSTALL += ["--disable-pip-version-check", "--no-warn-conflicts"]
# Run by the fit job as a fit: the VM's versions into a site folder of their own (the
# runtime's packages are untouched), then the site, fit job and helpers swapped in.
PIN = """import base64, hashlib, json, os, subprocess, sys
PINS, INSTALL, SOURCES = json.loads(ARGS)


def fit(tables):
    home = os.environ.get("FIT_HOME", "/content")
    tag = hashlib.sha256(repr(PINS).encode()).hexdigest()[:12]
    site = os.path.join(home, "vm_site_" + tag)
    if not os.path.isdir(site):
        part = site + ".part" + str(os.getpid())
        cmd = [sys.executable if a == "{python}" else a for a in INSTALL]
        cmd += ["--target", part, *PINS]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError("pip: " + (done.stderr or done.stdout)[-800:])
        os.rename(part, site)
    files = {"vm_site.txt": site.encode()}
    files |= {name: base64.b64decode(text) for name, text in SOURCES.items()}
    for name, data in files.items():
        tmp = os.path.join(home, "." + name + "." + str(os.getpid()))
        with open(tmp, "wb") as handle:
            handle.write(data)
        os.replace(tmp, os.path.join(home, name))
    return {}
"""


def payload(code: str, folder: Path, wall_s: float) -> dict[str, Any]:
    """The fit job: ``code`` and each released view of the snapshot ``folder``.

    Args:
        code: The claim's code (``fit`` and ``value``).
        folder: The jail's snapshot folder (mounted as ``/data`` there).
        wall_s: The fit's wall limit on the runtime, s.

    Returns:
        ``code``, ``wall_s`` and ``tables`` (view name to base64 parquet).
    """
    tables = {}
    for path in sorted(Path(folder).glob("*.pkl")):
        if not path.name.startswith("_"):  # _frame and temporary files aren't views
            data = pd.read_pickle(path).to_parquet()  # the Sandbox's pickle, as bytes
            tables[path.stem] = base64.b64encode(data).decode()
    return {"code": code, "tables": tables, "wall_s": wall_s}


def _state() -> Path:
    """``colab_llm.sh``'s state folder (the token; here also the start lock)."""
    run = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return Path(run, "ai_semi_colab")


def _token() -> str:
    """The proxy's token, re-read at each call so a restarted runtime's new one is used:
    ``colab_llm.sh``'s state file, else ``LLM_REMOTE_TOKEN``."""
    state = _state() / "token"
    if state.is_file():
        return state.read_text().strip()
    return os.environ.get("LLM_REMOTE_TOKEN", "")


def url(cfg: dict[str, Any], path: str) -> str:
    """The proxy's ``path`` (``LLM_REMOTE_URL`` wins over ``[sandbox] gpu_url``)."""
    return (os.environ.get("LLM_REMOTE_URL") or cfg["gpu_url"]).rstrip("/") + path


def _ask(
    cfg: dict[str, Any], body: bytes | None, timeout_s: float, path: str = "/fit"
) -> dict[str, Any]:
    """GET (no body) or POST ``<proxy>/fit`` (or a path under it); its JSON reply."""
    headers = {"Content-Type": "application/json"}
    token = _token()  # read per call: never kept or logged
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url(cfg, path), data=body, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout_s) as reply:
        return json.loads(reply.read())


def _job(cfg: dict[str, Any], job: dict, path: str) -> dict[str, Any]:
    """One job through the fit job: its reply, or its error."""
    body = json.dumps(job | {"wall_s": job.get("wall_s", cfg["gpu_wall_s"])}).encode()
    try:
        return _ask(cfg, body, job.get("wall_s", cfg["gpu_wall_s"]) + 60, path)
    except (OSError, ValueError, http.client.HTTPException) as error:  # down, timeout
        return {"error": f"{type(error).__name__}: {error}"}


def _probe(cfg: dict[str, Any]) -> dict[str, str] | None:
    """The runtime's versions (None from a fit job that predates the version check)."""
    got = _job(cfg, {"probe": list(CHECKED)}, "/fit/probe")  # imports them there
    return got.get("versions")


def _differ(vm: dict[str, str], there: dict[str, str] | None) -> str:
    """Each checked package whose version differs, both sides named; "" if none."""
    if there is None:
        return "the GPU runtime's package versions are unknown"
    pairs = [(n, there.get(n, "missing"), vm[n]) for n in CHECKED]
    return "; ".join(
        f"{n} {a} on the GPU runtime, {b} on the VM" for n, a, b in pairs if a != b
    )


def check(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compare the runtime's versions with the VM's; on a difference install the VM's
    in place (:data:`PIN`) and compare again.

    Returns:
        ``vm``, ``before`` and ``gpu`` (versions), ``pinned`` (an install ran),
        ``fixed`` (it made them match) and ``error`` ("" when they match).
    """
    vm = versions()
    before = there = _probe(cfg)
    out = {"vm": vm, "before": before, "pinned": False, "fixed": False, "error": ""}
    if _differ(vm, there):
        pins = [f"{n}=={vm[n]}" for n in CHECKED]
        sources = {"fit_job.py": ROOT / "scripts" / "colab_fit_job.py"}
        sources["helpers.py"] = ROOT / "src" / "ai_semi" / "methods" / "helpers.py"
        sources = {
            k: base64.b64encode(v.read_bytes()).decode() for k, v in sources.items()
        }
        code = PIN.replace("ARGS", repr(json.dumps([pins, INSTALL, sources])))
        got = _job(cfg, {"code": code, "tables": {}}, "/fit/pin")
        there = None if got.get("error") else _probe(cfg)
        out |= {
            "pinned": True,
            "fixed": not got.get("error") and not _differ(vm, there),
        }
        why = (got.get("error") or "").strip().splitlines()[-1:] or [_differ(vm, there)]
        out["error"] = "" if out["fixed"] else f"GPU start: versions: {why[0]}"
    return out | {"gpu": there}


def _start(cfg: dict[str, Any]) -> str:
    """Run ``gpu_start`` (``colab_llm.sh up``) with no LLM; its error, or ""."""
    env = os.environ | {"COLAB_MODELS": ""}  # the GPU fit only
    env |= {"COLAB_CLI": str(LOCAL["colab_cli"])} if LOCAL["colab_cli"] else {}
    with tempfile.TemporaryFile("w+") as out:  # no pipe a left-over child could hold
        try:
            done = subprocess.run(
                cfg["gpu_start"],
                cwd=ROOT,
                env=env,
                stdout=out,
                stderr=out,
                timeout=cfg["gpu_start_wall_s"],
            )
        except (OSError, subprocess.SubprocessError) as error:
            return f"GPU start: {type(error).__name__}: {error}"
        out.seek(0)
        tail = out.read()[-300:].strip()
    return f"GPU start: exit {done.returncode}: {tail}" if done.returncode else ""


def up(cfg: dict[str, Any]) -> dict[str, Any]:
    """Start the runtime if no proxy answers; one start at a time, across processes,
    so a fit that waited finds it up.

    Returns:
        ``started`` (this call ran the start), ``start_s`` (its wall time, s) and
        ``error`` ("" when the runtime is up).
    """
    _state().mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = os.open(_state(), os.O_RDONLY)  # the folder itself: no lock file
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)  # released when it closes
        try:
            _ask(cfg, None, 30.0)
            out = {"started": False, "start_s": 0.0, "error": ""}
        except DOWN:
            start = time.monotonic()
            error = _start(cfg)
            out = {"started": True, "start_s": round(time.monotonic() - start, 1)}
            out["error"] = error
        seen = hashlib.sha256(f"{url(cfg, '/fit')} {_token()}".encode()).hexdigest()
        if not out["error"] and seen not in MATCHED:  # once per runtime
            out["versions"] = check(cfg)
            out["error"] = out["versions"].pop("error")
            MATCHED.update([] if out["error"] else [seen])
        return out
    finally:
        os.close(lock)


def _fit(
    cfg: dict[str, Any],
    code: str,
    folder: Path,
    seed: int | None,
    trace_dirs: list[Path] | tuple = (),
    cutoff_h: float | None = None,
) -> dict:
    """The fit on the runtime (seeded, naming its versions): its reply, or its error."""
    job = payload(code, folder, cfg["gpu_wall_s"])
    job |= {"seed": seed, "versions_of": list(RECORDED)}
    rkey = hashlib.sha256(f"{url(cfg, '/fit')} {_token()}".encode()).hexdigest()
    return send_gpu_fit(
        rkey, job, list(trace_dirs), cutoff_h, lambda j: _job(cfg, j, "/fit")
    )


def _keep(
    box: Any, call: tuple, code: str, about: dict, got: dict, wall_s: float,
    trace_cutoff_h: float | None = None, fit_cutoff_h: float | None = None,
):  # fmt: skip
    """A GPU fit's whole record: state and model kind."""
    kept, (call_id, seed), state = box.kept, call, got.get("state")
    outputs = {
        "stdout": got.get("stdout_all", got.get("stdout") or ""),
        "stderr": got.get("stderr", ""),
        "error": got.get("error_all") or got.get("error"),
        "state": kept.put(base64.b64decode(state)) if state else None,
        "ran": not got.get("down"), "gpu": got.get("gpu", ""),
        "versions": {"vm": kept.vm, "gpu": got.get("versions")},
        "wall_s": wall_s, "fit_s": got.get("fit_s"), "values": None,
        "files": "not kept: files a GPU fit writes stay on the runtime's own disk",
        "model": got.get("model"),
    }  # fmt: skip
    inputs = {
        "tables": box.kept_tables(), "views": None,  # what it read isn't known
        "frame": None, "fit": True, "state": None,
        "tmp": {}, "fit_call": None, "trace_cutoff_h": trace_cutoff_h,
        "fit_cutoff_h": fit_cutoff_h,
    }  # fmt: skip
    head = {"call": call_id, "kind": "gpu_fit"} | about
    body = {"code": code, "seed": seed, "versions": kept.vm, "limits": {}}
    kept.write(head | body | {"inputs": inputs, "outputs": outputs})


def run(team: Any, code: str, frame: pd.DataFrame | None = None, **model: Any) -> dict:
    """The jail's :meth:`Sandbox.run`, with learned model fits sent to Colab GPU."""
    box, cfg = team.sandbox, team.acfg["sandbox"]
    fit_cut, val_cut = (
        model.pop("fit_cutoff_h", None),
        model.pop("trace_cutoff_h", team.now_h),
    )
    is_fit = bool(model.get("fit") and FIT.search(code))
    if not (is_fit and "gpu_fit" in team.on):
        if is_fit and fit_cut is not None:
            ab = model.pop("about", None) or {}
            return vm_split_fit(team, code, frame, ab, fit_cut, val_cut, STATISTIC)
        return box.run(code, frame, trace_cutoff_h=val_cut, **model)
    about = model.pop("about", None) or {}
    t_cut = val_cut if fit_cut is None else fit_cut
    if fit_cut is not None:
        box.snapshot(team.tables.cut(fit_cut))
        ab_t = about | {"trial": True, "fit_cutoff_h": fit_cut}
        trial = box.run(code, None, fit=True, about=ab_t, trace_cutoff_h=t_cut)
    else:
        trial = box.run(
            code, frame, about=about | {"trial": True}, trace_cutoff_h=t_cut, **model
        )
    error = str(trial.get("error") or "")
    if (trial.get("model") or {}).get("kind") == "statistic" and not error:
        if fit_cut is None:
            return trial | {"gpu": False, "note": STATISTIC}
        box.snapshot(team.tables)
        out = box.run(
            code, frame, state=trial["state"], about=about, trace_cutoff_h=val_cut
        )
        if out.get("error"):
            return out
        s_out = (trial.get("stdout") or "") + (out.get("stdout") or "")
        return out | {
            "state": trial["state"], "model": trial["model"],
            "stdout": s_out, "gpu": False, "note": STATISTIC,
        }  # fmt: skip
    if error and not NEEDS_GPU.search(error):
        if fit_cut is not None:
            box.snapshot(team.tables)
        return trial
    runtime = up(cfg)
    if runtime.get("versions", {}).get("pinned"):
        team.log("gpu_versions", **runtime["versions"])
    runtime.pop("versions", None)
    call = box.kept.next_call() if box.kept is not None else ("", None)
    start, error = time.monotonic(), runtime.pop("error")
    got = (
        {"error": error, "down": True}
        if error
        else _fit(cfg, code, box.folder, call[1], box.trace_dirs, t_cut)
    )
    wall_s, error = round(time.monotonic() - start, 1), str(got.get("error") or "")
    if box.kept is not None:
        _keep(
            box,
            call,
            code,
            about,
            got | {"model": trial.get("model")},
            wall_s,
            t_cut,
            fit_cut,
        )
    if fit_cut is not None:
        box.snapshot(team.tables)
    out = {}
    if not error and got.get("state"):
        out = box.run(
            code,
            frame,
            state=got["state"],
            about=about | {"fit_call": call[0]},
            trace_cutoff_h=val_cut,
        )
    team.log(
        "gpu_fit",
        ok=not error,
        gpu=got.get("gpu", ""),
        wall_s=wall_s,
        error=error,
        **runtime,  # started, start_s
    )
    if error or not got.get("state"):  # a failed start isn't the code's
        down = got.get("down") and error.strip().splitlines()[-1]
        down = f"GPU unavailable, so the code was not run: {down}" if down else ""
        return {
            "error": f"GPU fit: {error or 'no state'}",
            "stdout": got.get("stdout"),
            "why": down,
        }
    team.gpu_s = getattr(team, "gpu_s", 0.0) + cfg["gpu_fit_s"]
    return out | {
        "state": got["state"],
        "stdout": (got.get("stdout") or "") + (out.get("stdout") or ""),
        "gpu": True,
    }


def provenance(acfg: dict[str, Any]) -> dict[str, str]:
    """The runtime's GPU, for a job's provenance when ``gpu_fit`` is on (else nothing).

    Raises:
        ValueError: ``gpu_fit`` is on but ``[sandbox] gpu_fit_s`` is unset.
    """
    if "gpu_fit" not in acfg["team"]["features"]:
        return {}
    if "gpu_fit_s" not in acfg["sandbox"]:
        raise ValueError("gpu_fit needs [sandbox] gpu_fit_s (from a live Colab check)")
    try:
        return {"gpu": str(_ask(acfg["sandbox"], None, 30.0)["gpu"])}
    except DOWN as error:  # started by the first fit
        return {"gpu": f"on demand; at job start {type(error).__name__}: {error}"[:200]}
