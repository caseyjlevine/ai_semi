"""A job's arms: each runs its own fab (in a child process) and method, each in its own
process when there are several, and saves itself every fab day."""

from __future__ import annotations

import json
import multiprocessing.connection as mp_conn
import os
import pickle
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from ai_semi import saves
from ai_semi.agents.kept import key
from ai_semi.context import EventLog, PipeEventLog, RunContext
from ai_semi.fab.process import FORK, SourceProcess
from ai_semi.mask import DataMask
from ai_semi.orchestrator import Orchestrator
from ai_semi.registry import ADAPTERS, REGISTRY
from ai_semi.types import InfrastructureError

STORES = ("library", "cases", "past")  # the agents' stores a continued arm reads


def load_tables(cfg: dict[str, Any]) -> dict[str, Any]:
    """Every adapter's table (read-only datasets)."""
    return {name: REGISTRY[name]().load(cfg[name]) for name in ADAPTERS}


def restore(method: Any, saved: dict[str, Any], checker_cfg: dict[str, Any]) -> None:
    """Load a continued arm's saved method; this run's checker settings win (an older
    run saved its checker without ``max_open_h``)."""
    method.load(saved)
    checker = getattr(method, "checker", None)  # the team's, the script's, the human's
    if checker is not None:
        checker.cfg = checker_cfg


def load_arm_truth(
    arm_folder: Path, carried: dict[str, Any]
) -> tuple[dict, pd.DataFrame]:
    truth = json.loads((arm_folder / "sealed" / "truth.json").read_text())
    if carried["continued_from"]:
        begin = carried["count_from_h"]
        truth["events"] = [f for f in truth["events"] if f["onset_h"] >= begin]
    return truth, pd.read_parquet(arm_folder / "sealed" / "wafers.parquet")


def _start(
    carried: dict[str, Any], arm: str, folder: Path
) -> tuple[dict | None, str | None, dict[str, str]]:
    """Where an arm starts: its saved state, the fab line to load and the stores to
    read. A block continuation starts from the earlier job's end; a resume from the
    stopped job's last save, with its appended files carried to their saved sizes
    (its stores then read their own files)."""
    if not carried.get("from_folder"):
        return None, None, {}
    earlier = Path(carried["from_folder"]) / arm  # resolved by the parent: never find()
    if carried.get("resumed_from"):
        save = saves.latest(earlier)
        saved = saves.read(save)
        saves.carry(earlier, folder, saved["files"])
        return saved, str(save / saves.LINE), {f"{n}_from": "none" for n in STORES}
    saved = pickle.loads((earlier / "state.pkl").read_bytes())
    stores = {f"{n}_from": str(earlier / n) for n in STORES}
    return saved, str(earlier / "sealed" / "state.pkl"), stores


def execute_arm(
    cfg: dict[str, Any],
    job_folder: Path,
    carried: dict[str, Any],
    arm: str,
    events: EventLog | PipeEventLog,
    tables: dict,
) -> float | None:
    """Run one arm to its end (writing ``sealed/`` and ``state.pkl``), or to the day
    save after a stop was asked.

    Returns:
        None if it finished, else the hour of its last save, h.
    """
    job, resumed = cfg["run"]["job"], bool(carried.get("resumed_from"))
    folder, agents = job_folder / arm, cfg["agents"]
    folder.mkdir(parents=True, exist_ok=True)
    saved, line, stores = _start(carried, arm, folder)
    maintenance = REGISTRY[job["maintenance"]](cfg["fab"]["maintenance"])
    args = (cfg["fab"], tables, job["seed"], job["scenario"], maintenance, job["days"])
    trace_dir = None
    if cfg["fab"].get("traces", {}).get("enabled"):
        (folder / "traces").mkdir(parents=True, exist_ok=True)
        trace_dir = str(folder / "traces")
    make = REGISTRY[job["source"]]
    if line:
        kw = {"extend": not resumed} | ({"trace_dir": trace_dir} if trace_dir else {})
        make = partial(make.resume, line, **kw)
        agents = agents | {"team": agents["team"] | stores}
    elif trace_dir:
        make = partial(make, trace_dir=trace_dir)
    source = SourceProcess(partial(make, *args))
    ctx = RunContext(arm, folder, events, job["seed"])
    method = REGISTRY[arm](cfg["methods"] | {"agents": agents})
    ranker_cfg = cfg["run"]["ranker"] | {"fab": cfg["fab"]}
    ranker = REGISTRY[job["ranker"]](
        ranker_cfg, cfg["fab"]["timeline"]["wafers_per_lot"]
    )
    if saved:
        restore(method, saved["method"], cfg["methods"]["checker"])
        ranker.load(saved["ranker"])
        if resumed and saved.get("ranker_seeded") is not None:
            ranker._seeded = saved["ranker_seeded"]  # WM2Ranker.state() leaves it out
        elif hasattr(ranker, "seed_tables") and "wm2" not in saved["ranker"]:
            ranker.seed_tables(getattr(method, "tables", None))
    if resumed:  # counts go on; kept calls keep the stopped job's seeds (their key)
        ctx.n_events, ctx.n_rows = saved["events"], saved["rows"]
        if hasattr(method, "kept_key"):
            method.kept_key = saved["kept_key"]
    engineer = REGISTRY["engineer"](cfg["run"]["engineer"])
    loop_cfg = cfg["run"]["orchestrator"] | {
        "wafer_cost_usd": cfg["costs"]["wafer_costs_usd"][0],
        "tool_hour_cost_usd": cfg["costs"]["tool_hour_cost_usd"],
    }
    mask = DataMask(job["hide"]) if job["hide"] else None
    loop = Orchestrator(source, method, ranker, engineer, ctx, loop_cfg, mask)
    if saved:
        loop.load(saved["loop"])
    at = [0.0]

    def save(now_h: float) -> bool:
        """The arm, whole, at ``now_h``; True if a stop was asked."""
        state = {"method": method.state(), "ranker": ranker.state()}
        state["loop"] = loop.state() | {"last_ranked": loop.last_ranked}
        state["ranker_seeded"] = getattr(ranker, "_seeded", None)
        state["kept_key"] = getattr(method, "kept_key", "") or key(job["seed"], folder)
        counts = {"events": ctx.n_events, "rows": ctx.n_rows}
        events.saved(saves.prepare(folder, now_h, state, source.save, counts))
        at[0] = now_h
        return saves.stop_asked(job_folder)

    if loop.run(save, resumed):
        source.close()
        return at[0]
    save(ctx.now_h)  # at the end too: a stopped job's finished arm resumes from it
    source.finish(str(folder / "sealed"))
    state = {"method": method.state(), "ranker": ranker.state(), "loop": loop.state()}
    with (folder / "state.pkl").open("xb") as handle:
        pickle.dump(state, handle)
    return None


def _arm_worker(
    conn: Any,
    cfg: dict[str, Any],
    job_folder: Path,
    carried: dict[str, Any],
    arm: str,
    tables: dict | None,
) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    try:
        if cfg["run"]["job"]["ranker"] == "wm2":
            import torch

            torch.set_num_threads(2)
        arm_tables = tables if tables is not None else load_tables(cfg["adapters"])
        events = PipeEventLog(conn)
        at_h = execute_arm(cfg, job_folder, carried, arm, events, arm_tables)
        conn.send(("done", arm) if at_h is None else ("stopped", arm, at_h))
    except BaseException as exc:  # noqa: BLE001
        try:
            conn.send(("error", arm, type(exc).__name__, str(exc)))
        except OSError:
            pass
    finally:
        conn.close()


def run_arms_parallel(
    cfg: dict[str, Any],
    folder: Path,
    carried: dict[str, Any],
    tables: dict | None,
    events: EventLog,
) -> dict[str, float | None]:
    """Run every arm concurrently in its own ``FORK.Process``, draining events live.

    Returns:
        Each arm's stop hour, h (None: it finished).
    """
    arm_names = list(cfg["run"]["job"]["arms"])
    procs: dict[str, Any] = {}
    conns: dict[Any, str] = {}
    ended: dict[str, float | None] = {}
    for arm in arm_names:
        recv_c, send_c = FORK.Pipe(duplex=False)
        proc = FORK.Process(
            target=_arm_worker,
            args=(send_c, cfg, folder, carried, arm, tables),
            daemon=False,
        )
        proc.start()
        send_c.close()
        procs[arm], conns[recv_c] = proc, arm
    failure: Exception | None = None
    try:
        while conns and failure is None:
            for rconn in mp_conn.wait(list(conns)):
                try:
                    msg = rconn.recv()
                except EOFError:
                    rconn.close()
                    conns.pop(rconn, None)
                    continue
                if msg[0] == "event":
                    events.write(msg[1])
                elif msg[0] == "rows":
                    events.rows(msg[1], msg[2])
                elif msg[0] == "saved":  # everything the arm sent before it is logged
                    events.saved(Path(msg[1]))
                elif msg[0] in ("done", "stopped"):
                    ended[msg[1]] = msg[2] if msg[0] == "stopped" else None
                    rconn.close()
                    conns.pop(rconn, None)
                elif msg[0] == "error":
                    _, bad_arm, kind, text = msg
                    cls = (
                        InfrastructureError
                        if kind == "InfrastructureError"
                        else (ValueError if kind == "ValueError" else RuntimeError)
                    )
                    failure = cls(f"arm {bad_arm}: {text}")
                    break
    finally:
        for rconn in list(conns):
            rconn.close()
        for proc in procs.values():
            if failure is not None and proc.is_alive():
                proc.terminate()
            proc.join(timeout=30)
    if failure is not None:
        raise failure
    for arm, proc in procs.items():
        if arm not in ended or proc.exitcode != 0:
            raise RuntimeError(f"arm {arm} exited with code {proc.exitcode}")
    return ended
