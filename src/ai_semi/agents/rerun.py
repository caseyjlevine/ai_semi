"""Rerun the agents' kept code runs on their kept inputs.

Each call in an arm's ``kept/index.jsonl`` runs again in the same jail on its own
tables, frame, fitted state, ``/tmp`` files (put back first) and seed; the report says,
call by call, whether stdout, the error, the files written and value's outputs match. A
GPU fit is refitted on the VM's CPU (or, with ``gpu``, on a runtime that is already up:
never started here) and checked by value's outputs from the refitted state. Only
complete lines are read, so it runs while the arm still writes.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai_semi import config
from ai_semi.agents import gpu as colab
from ai_semi.agents.kept import CALLS, Z, read, unpack
from ai_semi.agents.kept import where as kept_file
from ai_semi.agents.sandbox import Sandbox
from ai_semi.config import find
from ai_semi.traces import trace_chain

RTOL, ATOL = 1e-5, 1e-8  # numpy.allclose's defaults: floating point across machines
NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _close(a: list | None, b: list | None) -> bool:
    """Value outputs alike: the same rows missing, the rest within tolerance."""
    if a is None or b is None or len(a) != len(b):
        return a is None and b is None
    x = np.array([np.nan if v is None else v for v in a], dtype=float)
    y = np.array([np.nan if v is None else v for v in b], dtype=float)
    return bool(np.allclose(x, y, rtol=RTOL, atol=ATOL, equal_nan=True))


def _text(a: str, b: str) -> str:
    """ "" when two outputs match (numbers within tolerance), else the first line that
    differs, both ways."""
    if a == b:
        return ""
    if NUMBER.sub("#", a) == NUMBER.sub("#", b):
        x, y = (np.array(NUMBER.findall(s), dtype=float) for s in (a, b))
        if np.allclose(x, y, rtol=RTOL, atol=ATOL, equal_nan=True):
            return ""
    for one, two in zip(a.splitlines() + [""], b.splitlines() + [""], strict=False):
        if one != two:
            return f"kept {one[:200]!r}, rerun {two[:200]!r}"
    return "the outputs differ in length"


def _blob_dirs(record: dict, arm: Path) -> list[Path]:
    """Candidate ``kept/blobs`` folders for ``record``, ``runs/`` then ``archive/``."""
    job, name = record.get("job"), Path(arm).name
    if not job:
        return [Path(arm) / "kept" / "blobs"]
    root = Path(arm).parents[2]
    out: list[Path] = []
    with contextlib.suppress(FileNotFoundError):
        out.append(find(Path("runs") / job / name / "kept" / "blobs", root))
    for base in dict.fromkeys((root, config.RESULTS_DIR, *config.EARLIER_RESULTS)):
        for folder in sorted((base / "archive").glob(f"{job}*")):
            where = folder / name / "kept" / "blobs"
            if where.is_dir():
                out.append(where)
    return out


def blob_path(record: dict, arm: Path, sha: str) -> Path:
    """Resolve one blob ``sha`` across ``runs/<id>`` and ``archive/<id>*``."""
    for where in _blob_dirs(record, arm):
        candidate = kept_file(where, sha)
        if candidate.exists():
            return candidate
    job = record.get("job") or Path(arm).parent.name
    msg = f"call {record['call']}: blob {sha[:12]} of job {job}"
    raise FileNotFoundError(f"{msg} is in no runs/ or archive/ folder")


def blobs(record: dict, arm: Path) -> Path:
    """Folder holding ``record``'s blobs (prefers one holding all of its input shas)."""
    dirs = _blob_dirs(record, arm)
    inputs = record["inputs"]
    shas = [
        s
        for s in [
            *inputs["tables"].values(),
            inputs["frame"],
            inputs["state"],
            *inputs["tmp"].values(),
        ]
        if s
    ]
    for where in dirs:
        if where.is_dir() and all(kept_file(where, s).exists() for s in shas):
            return where
    for where in dirs:
        if where.is_dir() and (
            not shas or any(kept_file(where, s).exists() for s in shas)
        ):
            return where
    job = record.get("job") or Path(arm).parent.name
    raise FileNotFoundError(
        f"call {record['call']}: job {job}'s blobs are in no runs/ or archive/ folder"
    )


def _last(error: str | None) -> str:
    return (error or "").strip().splitlines()[-1] if error else ""


class _Runner:
    """The jails a rerun uses, over one staging folder of the call's inputs."""

    def __init__(self, arm: Path, out: Path, acfg: dict[str, Any]) -> None:
        self.arm, self.data = Path(arm), Path(out) / "data"
        (self.data / "_tmp").mkdir(parents=True, exist_ok=True)
        cfg, on = acfg["sandbox"], set(acfg["team"]["features"])
        preload = cfg["preload"] if "model_claims" in on else []
        t_dirs = trace_chain(self.arm)
        self.box = Sandbox(self.data, cfg, preload, trace_dirs=t_dirs)
        long = cfg | {"wall_s": cfg["gpu_wall_s"], "cpu_s": int(cfg["gpu_wall_s"])}
        self.cpu = Sandbox(self.data, long, preload, trace_dirs=t_dirs)
        self.cfg = cfg

    def close(self) -> None:
        self.box.close()
        self.cpu.close()

    def _link(self, record: dict, sha: str, name: str) -> None:
        """Put a kept blob in the staging folder as ``name`` (a link, else a copy)."""
        source, target = blob_path(record, self.arm, sha), self.data / name
        if source.name.endswith(Z):  # kept compressed: staged whole, unpacked
            tmp = target.with_name(f"_{target.name}.{os.getpid()}")
            tmp.write_bytes(unpack(source))
            os.replace(tmp, target)
            return
        if target.exists() and os.path.samefile(source, target):
            return  # renaming a link onto itself would leave the temporary name
        tmp = target.with_name(f"_{target.name}.{os.getpid()}")
        try:
            os.link(source, tmp)
        except OSError:  # another file system
            shutil.copyfile(source, tmp)
        os.replace(tmp, target)

    def stage(self, record: dict) -> dict[str, str]:
        """The call's views in place (one it never read stands in); its ``/tmp``
        files, to restore."""
        kept_views, names = record["inputs"]["tables"], record["inputs"].get("views")
        for name, sha in kept_views.items():
            self._link(record, sha, f"{name}.pkl")
        absent = [n for n in names or () if n not in kept_views]  # None: all kept
        views = json.dumps({"names": names, "not_kept": absent})
        (self.data / "_views.json").write_text(views)  # the jail's VIEWS_FILE
        restore = {}
        for path, sha in record["inputs"]["tmp"].items():
            if not (self.data / "_tmp" / sha).exists():
                self._link(record, sha, f"_tmp/{sha}")
            restore[path] = f"_tmp/{sha}"
        return restore

    def blob(self, record: dict, sha: str | None) -> bytes:
        return unpack(blob_path(record, self.arm, sha)) if sha else b""

    def frame(self, record: dict) -> pd.DataFrame | None:
        sha = record["inputs"]["frame"]
        blob = unpack(blob_path(record, self.arm, sha)) if sha else None
        return pd.read_pickle(io.BytesIO(blob)) if sha else None


def _compare(record: dict, got: dict, stdout: str, values: list | None) -> dict:
    """What differs between a kept call and its rerun, by kind."""
    out, why = record["outputs"], {}
    if _last(out["error"]) != _last(got.get("error_all") or got.get("error")):
        why["error"] = (
            f"kept {_last(out['error'])!r}, rerun {_last(got.get('error'))!r}"
        )
    if text := _text(stdout, got.get("stdout_all", "")):
        why["stdout differs"] = text
    if record["kind"] == "run_python" and out["files"] != got.get("tmp_written", {}):
        why["files differ"] = f"kept {sorted(out['files'])}, rerun"
        why["files differ"] += f" {sorted(got.get('tmp_written', {}))}"
    if record["kind"] != "run_python" and not _close(values, got.get("values")):
        kind = "values" if record["kind"] == "value" else "fit"
        rows = f"{len(values or [])} rows kept, {len(got.get('values') or [])} rerun"
        why[f"{kind} outside tolerance"] = rows
    return why


def _one(run: _Runner, record: dict, paired: dict | None, on_gpu: bool) -> dict:
    """Rerun one call; ``paired`` is the value run that used a GPU fit's state."""
    seed, restore, code = record["seed"], run.stage(record), record["code"]
    kind, out = record["kind"], record["outputs"]
    t_cut = record["inputs"].get("trace_cutoff_h", record.get("t_h"))
    state = base64.b64encode(run.blob(record, record["inputs"]["state"])).decode()
    if kind == "run_python":
        return _compare(
            record,
            run.box.run(
                code, state=state, seed=seed, restore=restore, trace_cutoff_h=t_cut
            ),
            out["stdout"],
            None,
        )
    if kind in ("value", "fit"):
        frame = run.frame(record)
        got = run.box.run(
            code,
            frame,
            fit=kind == "fit",
            state=state,
            seed=seed,
            restore=restore,
            trace_cutoff_h=t_cut,
        )
        return _compare(record, got, out["stdout"], out["values"])
    if not out.get("ran", True):  # no GPU runtime: nothing ran, nothing to compare
        return {"never ran": _last(out["error"])}
    if paired is None:  # a GPU fit that never reached value (it failed): its error
        got = run.cpu.run(
            code, None, fit=True, seed=seed, restore={}, trace_cutoff_h=t_cut
        )
        return _compare(record, got, out["stdout"], None) if out["error"] else {}
    frame, stdout = run.frame(paired), out["stdout"] + paired["outputs"]["stdout"]
    p_cut = paired["inputs"].get("trace_cutoff_h", paired.get("t_h"))
    if on_gpu:
        fitted = colab._fit(run.cfg, code, run.data, seed, run.box.trace_dirs, t_cut)
        p_restore = run.stage(paired)
        got = run.box.run(
            code,
            frame,
            state=fitted.get("state", ""),
            seed=paired["seed"],
            restore=p_restore,
            trace_cutoff_h=p_cut,
        )
        got["stdout_all"] = fitted.get("stdout_all", "") + got.get("stdout_all", "")
    else:
        fitted = run.cpu.run(
            code, None, fit=True, seed=seed, restore={}, trace_cutoff_h=t_cut
        )
        if fitted.get("error") or not fitted.get("state"):
            got = fitted
        else:
            p_restore = run.stage(paired)
            got = run.box.run(
                code,
                frame,
                state=fitted["state"],
                seed=paired["seed"],
                restore=p_restore,
                trace_cutoff_h=p_cut,
            )
            got["stdout_all"] = fitted.get("stdout_all", "") + got.get("stdout_all", "")
    return _compare(record | {"kind": "fit"}, got, stdout, paired["outputs"]["values"])


def rerun(
    arm: Path,
    out: Path,
    acfg: dict[str, Any],
    call: str | None = None,
    since: str | None = None,
    gpu: bool = False,
) -> dict[str, Any]:
    """Rerun an arm's kept calls and write ``report.json`` in ``out``.

    Args:
        arm: The arm's run folder (holding ``kept/``).
        out: A new folder for this rerun's staging and report.
        acfg: The run's agents config (its ``[sandbox]`` and features).
        call: Only this call id; since: only calls after this id.
        gpu: Refit GPU fits on a runtime that is already up (else on the CPU).

    Returns:
        ``kept`` (calls in the record), ``rerun``, ``matched`` (ids), ``mismatched``
        (kind of difference to the calls and why), ``fits_on`` and the tolerance.
    """
    records = read(Path(arm) / "kept")
    calls = [r for r in records if r.get("kind") in CALLS]
    picked = [r for r in calls if (call is None or r["call"] == call)]
    picked = [r for r in picked if since is None or r["call"] > since]
    paired = {r["inputs"]["fit_call"]: r for r in calls if r["inputs"].get("fit_call")}
    on_gpu = gpu
    if gpu:
        try:
            colab._ask(acfg["sandbox"], None, 30.0)
        except colab.DOWN:  # never started from here
            on_gpu = False
    run = _Runner(Path(arm), out, acfg)
    matched, mismatched = [], {}
    try:
        for record in picked:
            why = _one(run, record, paired.get(record["call"]), on_gpu)
            for kind, text in why.items():
                entry = {"call": record["call"], "kind": record["kind"], "why": text}
                mismatched.setdefault(kind, []).append(entry)
            if not why:
                matched.append(record["call"])
    finally:
        run.close()
    report = {"arm": str(arm), "kept": len(calls), "rerun": len(picked)}
    report |= {"matched": matched, "mismatched": mismatched}
    report |= {"fits_on": "gpu" if on_gpu else "cpu", "rtol": RTOL, "atol": ATOL}
    with (Path(out) / "report.json").open("x") as handle:
        json.dump(report, handle, indent=1)
    return report
