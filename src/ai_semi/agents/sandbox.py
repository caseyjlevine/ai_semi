"""Sandbox for agent-written Python, in a bubblewrap jail.

The code sees only ``/data`` (a read-only snapshot of the team's released tables),
``/agentlib`` (the server and the ``compare`` helpers), the venv and ``/usr``. Every
namespace is unshared (no network) and the sealed folders are never mounted. One
server per arm imports pandas once; each call runs in a forked child with CPU, memory
and wall-clock limits. With a :class:`Kept` record each call is seeded and
kept whole, outside the jail.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from ai_semi.agents.kept import FIT, Kept
from ai_semi.released import ReleasedTables
from ai_semi.traces import can_cut_fit, expand_values, value_slice
from ai_semi.types import SOURCES, InfrastructureError

PACKAGE = Path(__file__).resolve().parents[1]
VIEWS = (*SOURCES, "trace_stats", "trace", "depth", "film", "adi_cd")


def _trace_binds(dirs: list[Path]) -> tuple[list[Path], list[str]]:
    mounted = [d for d in dirs if d.is_dir()]
    binds = [
        a
        for i, d in enumerate(mounted)
        for a in ("--ro-bind", str(d), f"/traces/seg_{i}")
    ]
    return mounted, binds


class Sandbox:
    """Runs agent code on a snapshot of released data.

    Args:
        folder: Working folder for snapshots (mounted read-only as ``/data``).
        cfg: ``agents.toml [sandbox]`` limits (``wall_s``, ``cpu_s``, ``mem_mb``).
        preload: Modules the server imports once, before any call (model claims).
        kept: The arm's record of code runs, or None.
        trace_dirs: Ordered ``<arm>/traces`` folders mounted read-only.
    """

    def __init__(
        self,
        folder: Path,
        cfg: dict[str, Any],
        preload: list[str] | tuple = (),
        kept: Kept | None = None,
        trace_dirs: list[Path] | tuple = (),
    ) -> None:
        self.folder, self.cfg, self.preload = Path(folder), cfg, list(preload)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.proc: subprocess.Popen | None = None
        self.sizes: dict[str, int] = {}
        self.kept, self.hashes = kept, {}  # view name -> its kept sha256
        self.trace_dirs = [Path(d) for d in trace_dirs]
        self._mounted: list[Path] = []

    def _start(self) -> None:
        if shutil.which("bwrap") is None:
            raise InfrastructureError("bubblewrap (bwrap) is not installed")
        venv, agentlib = Path(sys.prefix), "/agentlib"
        cmd = ["bwrap", "--ro-bind", "/usr", "/usr", "--ro-bind", str(venv), str(venv)]
        for link in ("lib", "bin", "lib64"):
            cmd += ["--symlink", f"usr/{link}", f"/{link}"]
        self._mounted, binds = _trace_binds(self.trace_dirs)
        cmd += ["--ro-bind", str(self.folder), "/data", *binds]
        for src, name in (
            ("agents/sandbox_server.py", "server.py"),
            ("methods/helpers.py", "helpers.py"),
        ):
            cmd += ["--ro-bind", str(PACKAGE / src), f"{agentlib}/{name}"]
        cmd += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--unshare-all"]
        cmd += ["--die-with-parent", "--new-session", "--chdir", "/tmp"]
        cmd += [
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "1",
            "--setenv",
            "OMP_NUM_THREADS",
            "1",
        ]
        log = open(self.folder / "_server.log", "a")  # noqa: SIM115 (the server's stderr)
        cmd += [str(venv / "bin" / "python"), "-I", f"{agentlib}/server.py"]
        cmd += self.preload
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True
        )

    def snapshot(self, tables: ReleasedTables) -> None:
        """Write the views that changed since the last snapshot (atomic replace)."""
        for name in VIEWS:
            frame = tables.view(name)
            if len(frame) != self.sizes.get(name):
                self._write(frame, f"{name}.pkl")
                self.sizes[name] = len(frame)
                self.hashes.pop(name, None)  # kept once a call reads this version

    def kept_tables(self, read: list[str] | None = None) -> dict[str, str]:
        """The views a call read (``None``: unknown, so all), each version kept once:
        view name to its sha256."""
        names = [n for n in self.sizes if read is None or n in read]
        for name in names:
            if name not in self.hashes:
                self.hashes[name] = self.kept.put_file(self.folder / f"{name}.pkl")
        return {name: self.hashes[name] for name in names}

    def _write(self, frame: pd.DataFrame, name: str) -> None:
        tmp = self.folder / f"_{name}.tmp"
        frame.to_pickle(tmp)
        os.replace(tmp, self.folder / name)

    def run(
        self,
        code: str,
        frame: pd.DataFrame | None = None,
        fit: bool = False,
        state: str = "",
        about: dict[str, Any] | None = None,
        seed: int | None = None,
        restore: dict[str, str] | None = None,
        trace_cutoff_h: float | None = None,
    ) -> dict[str, Any]:
        """Run ``code``; with ``frame``, also call its ``value(frame)``.

        A model claim's code also defines ``fit(tables)``: with ``fit`` it runs once and
        ``value(frame, state)`` scores with its result; with ``state`` (that result, a
        base64 pickle opened only in the jail) it scores without refitting.
        ``about`` (who, when, which tool) goes in the kept record, which also sets the
        seed; a rerun passes ``seed`` and ``restore`` (``/tmp`` path to a /data file).

        Returns:
            ``stdout`` (text, cut), ``error`` (traceback text, if any), with a frame
            ``values`` (one float or None per frame row), after a fit ``state``, with a
            state ``model`` (its kind and class), and ``why`` when a state
            can't be loaded; then what the record keeps.

        Raises:
            InfrastructureError: If the jail cannot start or its server dies.
        """
        if (
            self.proc is not None
            and [d for d in self.trace_dirs if d.is_dir()] != self._mounted
        ):
            self.close()
        if self.proc is None:
            self._start()
        if self.proc.poll() is not None:
            raise InfrastructureError(f"sandbox server exited ({self.proc.returncode})")
        call_id, seed = self.kept.next_call() if self.kept else ("", seed)
        cfg = self.cfg
        t_dirs = [f"/traces/seg_{i}" for i in range(len(self._mounted))]
        request = {"code": code, "wall_s": cfg["wall_s"], "cpu_s": cfg["cpu_s"]}
        request |= {"mem_bytes": int(cfg["mem_mb"]) * 2**20, "fit": fit, "state": state}
        request |= {"trace_dirs": t_dirs, "trace_cutoff_h": trace_cutoff_h}
        request |= {"seed": seed} | (
            {"restore": restore} if restore is not None else {}
        )
        if frame is not None:
            self._write(frame, "_frame.pkl")
            request["frame"] = "_frame.pkl"
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise InfrastructureError("sandbox server died (see _server.log)")
        reply = json.loads(line)
        blobs = reply.pop("blobs", {})
        if self.kept is not None:
            self._keep(call_id, request, reply, blobs, dict(about or {}))
        return reply

    def _keep(self, call_id: str, request: dict, reply: dict, blobs: dict, about: dict):
        """One whole record of a call, after its blobs."""
        kept = self.kept
        for data in blobs.values():  # /tmp files as the jail found and left them
            kept.put(base64.b64decode(data))
        put = kept.put
        frame = (
            kept.put_file(self.folder / "_frame.pkl") if "frame" in request else None
        )
        fitted = bool(request["fit"] and FIT.search(request["code"]))
        kind = "fit" if fitted else "value" if frame else "run_python"
        inputs = {"tables": self.kept_tables(reply.get("read"))}
        inputs |= {"views": reply.get("views"), "frame": frame, "fit": request["fit"]}
        inputs["state"] = (
            put(base64.b64decode(request["state"])) if request["state"] else None
        )
        inputs |= {
            "tmp": reply.get("tmp_before", {}),
            "fit_call": about.pop("fit_call", None),
            "trace_cutoff_h": request.get("trace_cutoff_h"),
            "fit_cutoff_h": about.pop("fit_cutoff_h", None),
        }
        outputs = {"stdout": reply.get("stdout_all", reply.get("stdout", ""))}
        outputs |= {
            "stderr": reply.get("stderr", ""),
            "error": reply.get("error_all") or reply.get("error"),
        }
        outputs |= {
            "values": reply.get("values"),
            "files": reply.get("tmp_written", {}),
            "files_not_kept": reply.get("tmp_not_kept", {}),
        }
        outputs["state"] = (
            put(base64.b64decode(reply["state"])) if reply.get("state") else None
        )
        outputs |= {"wall_s": reply.get("wall_s"), "cpu_s": reply.get("cpu_s")}
        outputs["model"] = reply.get("model")  # learned (its class) or not
        limits = {k: request[k] for k in ("wall_s", "cpu_s", "mem_bytes")}
        limits["kept_file_bytes"] = reply.get("kept_file_bytes")  # a /tmp file's cap
        head = {"call": call_id, "kind": kind} | about
        body = {"code": request["code"], "seed": request["seed"], "versions": kept.vm}
        kept.write(
            head | body | {"limits": limits, "inputs": inputs, "outputs": outputs}
        )

    def close(self) -> None:
        """Stop the server."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


def vm_split_fit(
    team: Any,
    code: str,
    frame: pd.DataFrame | None,
    about: dict[str, Any],
    fit_cut: float,
    val_cut: float,
    stat_note: str,
) -> dict[str, Any]:
    """Fit cut at ``fit_cut`` on VM CPU, then re-snapshot full tables and score."""
    box = team.sandbox
    box.snapshot(team.tables.cut(fit_cut))
    n0 = box.kept.n if box.kept is not None else 0
    ab_fit = about | {"fit_cutoff_h": fit_cut}
    fitted = box.run(code, None, fit=True, about=ab_fit, trace_cutoff_h=fit_cut)
    fit_id = f"{box.kept.n:06d}" if box.kept is not None and box.kept.n > n0 else None
    box.snapshot(team.tables)
    if fitted.get("error") or not fitted.get("state"):
        return fitted
    av = about | ({"fit_call": fit_id} if fit_id else {})
    out = box.run(code, frame, state=fitted["state"], about=av, trace_cutoff_h=val_cut)
    if out.get("error"):
        return out
    stat = (fitted.get("model") or {}).get("kind") == "statistic"
    extra = {"note": stat_note} if stat else {}
    stdout = (fitted.get("stdout") or "") + (out.get("stdout") or "")
    return out | {
        "state": fitted["state"],
        "model": fitted.get("model"),
        "stdout": stdout,
        "gpu": False,
        **extra,
    }


def claim_trial(
    ctx: Any,
    view: str,
    frame: pd.DataFrame,
    since_h: float,
    code: str,
    fit: bool,
    state: str,
    has_fit: bool,
) -> tuple[dict[str, Any], float | None, list[Any] | None]:
    """Run a claim's trial ``fit``/``value`` with pre-lookback cut and 504 h slice."""
    if not code:
        return {}, None, None
    cut_h = since_h - ctx.cfg["checker"]["lookback_h"]
    fit_cut = (
        cut_h if fit and has_fit and can_cut_fit(ctx.tables, view, cut_h) else None
    )
    sub, mask = value_slice(frame, since_h, ctx.cfg["checker"])
    trial = ctx.run_code(code, sub, fit=fit, state=state, fit_cutoff_h=fit_cut)
    if trial.get("error"):
        why = trial["error"].strip().splitlines()[-1]
        raise ValueError(trial.get("why") or f"code must run on the {view} view: {why}")
    return trial, fit_cut, expand_values(frame, mask, trial.get("values"))
