"""A job: one source config, its arms run paired on the same seed, then the scorer.

Each job has a content-addressed folder (config + code version) that is never
overwritten: a finished job is reused, an unfinished one is moved to ``attempts/``.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import platform
import shutil
import tomllib
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_semi import saves
from ai_semi.agents import gpu
from ai_semi.agents.llm import provider_url
from ai_semi.arms import (  # noqa: F401 (load_tables, restore: imported from here too)
    execute_arm,
    load_arm_truth,
    load_tables,
    restore,
    run_arms_parallel,
)
from ai_semi.config import RESULTS_DIR, code_version, find, load
from ai_semi.context import EventLog
from ai_semi.fab.process import FORK, warm_up
from ai_semi.features import check
from ai_semi.interfaces import Ranker
from ai_semi.registry import ADAPTERS, REGISTRY
from ai_semi.scoring.score import score_job

CONFIGS = ("run", "fab", "methods", "costs", "adapters", "agents")
OLD_ROLES = {"dep": "secom", "maps": "wm811k", "sort": "wafer_sort"}  # before Nov 22
TIMING = (  # methods settings a continuation may change
    ("checker", "window_h"),
    ("checker", "view_window_h"),
    ("human", "one_at_a_time"),
    ("human", "streams"),
)


def _in_todays_form(
    before: dict[str, Any], now: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """A recorded run's settings in today's form, and what was mapped. Only the Nov 22
    changes: the pools keys were renamed (the line's rows proven identical) and
    ``checker.max_open_h`` was added. Anything else must still match."""
    cfg, mapped = json.loads(json.dumps(before)), []
    pools = cfg["fab"]["pools"]
    if "roles" not in pools and "etch" in pools:  # the datasets the old code named
        pop = pools.pop
        roles = {"etch": pop("etch"), "after_clean": pop("etch_after_clean")}
        pools["roles"] = roles | OLD_ROLES
        mapped.append("fab.pools.etch, etch_after_clean -> pools.roles (task 033)")
    checker = cfg["methods"]["checker"]
    if "max_open_h" not in checker:
        checker["max_open_h"] = now["methods"]["checker"]["max_open_h"]
        mapped.append(f"methods.checker.max_open_h added: {checker['max_open_h']}")
    if "traces" not in cfg["fab"]:
        cfg["fab"]["traces"] = {
            "enabled": False,
            "shape_k": now["fab"]["traces"]["shape_k"],
        }
        mapped.append("fab.traces added (enabled = false; task 052)")
    script = cfg["methods"]["fixed_script"]
    if "trace_claims_per_sweep" not in script:
        val = now["methods"]["fixed_script"]["trace_claims_per_sweep"]
        script["trace_claims_per_sweep"] = val
        mapped.append(f"methods.fixed_script.trace_claims_per_sweep added: {val}")
    if "view_window_h" not in checker:
        checker["view_window_h"] = {}
        mapped.append("methods.checker.view_window_h added: {} (task 053)")
    if "human" not in cfg["methods"]:
        cfg["methods"]["human"] = now["methods"]["human"] | {"one_at_a_time": False}
        mapped.append("methods.human added (one_at_a_time = false; task 053)")
    return cfg, mapped


def _new_timing(before: dict[str, Any], now: dict[str, Any]) -> list[str]:
    """A block continuing a finished run may take today's checker windows
    and human attention (the run's arms then differ in attention, not statistics)."""
    mapped = []
    for part, key in TIMING:
        old, new = before["methods"][part][key], now["methods"][part][key]
        if old != new:
            before["methods"][part][key] = new
            mapped.append(f"methods.{part}.{key}: {old} -> {new} on continuation")
    return mapped


def _part(cfg: dict[str, Any], name: str) -> Any:
    """A config part a continuation checks; ``run.job`` without the settings that
    change no fab day (a resume must match the stopped job's)."""
    if name != "run.job":
        return cfg[name]
    loose = ("continue_from", "explorer", "dev", "parallel_arms")
    return {k: v for k, v in cfg["run"]["job"].items() if k not in loose}


def shard_files(paths: list[Path], shard: str) -> list[Path]:
    """Shard ``"k/n"``: every n-th job file (sorted by name) from the k-th (1-based).

    Raises:
        ValueError: If ``shard`` is not k/n with 1 <= k <= n.
    """
    k, _, n = shard.partition("/")
    if not (k.isdigit() and n.isdigit() and 1 <= int(k) <= int(n)):
        raise ValueError(f"shard must be k/n with 1 <= k <= n, got {shard!r}")
    return sorted(map(Path, paths))[int(k) - 1 :: int(n)]


def run_files(
    paths: list[Path], workers: int = 1, shard: str = "1/1", results: Path = RESULTS_DIR
) -> dict[str, str]:
    """Run this shard's job files (TOML: config name -> overrides), ``workers`` jobs
    at a time, each in its own process; a job's arms run in parallel when configured.

    Returns:
        Job file -> job id.
    """
    mine = shard_files(paths, shard)
    overrides = [tomllib.loads(path.read_text()) for path in mine]
    dev = all(o.get("run", {}).get("job", {}).get("dev") for o in overrides)
    check(["job_pool"], dev)
    if workers <= 1:
        ids = [_run(o, results) for o in overrides]
    else:
        with ProcessPoolExecutor(workers, mp_context=FORK) as pool:
            ids = list(pool.map(_run, overrides, [results] * len(mine)))
    return dict(zip(map(str, mine), ids, strict=True))


def _run(overrides: dict[str, Any], results: Path) -> str:
    job = Job(overrides, results)
    job.run()
    return job.job_id


class Job:
    """Run every arm of one job and score them.

    Args:
        overrides: Per config file (``run``, ``fab``, ...), merged into the defaults.
        results: Root of the results tree.
        tables: Adapter tables, if already loaded (tests; sweeps).
    """

    def __init__(
        self,
        overrides: dict[str, Any] | None = None,
        results: Path = RESULTS_DIR,
        tables: dict | None = None,
    ) -> None:
        overrides = overrides or {}
        self.cfg = {name: load(name, overrides.get(name)) for name in CONFIGS}
        self.code = code_version()
        text = json.dumps(self.cfg, sort_keys=True) + self.code
        self.job_id = hashlib.blake2b(text.encode(), digest_size=6).hexdigest()
        self.folder = Path(results) / "runs" / self.job_id
        self.tables = tables

    def plugins(self) -> list[str]:
        """Names of every plug-in this job uses."""
        job, team = self.cfg["run"]["job"], self.cfg["agents"]["team"]
        names = [job["source"], "source_process", job["maintenance"], job["ranker"]]
        names += ["engineer", *job["arms"], *ADAPTERS]
        per_machine = self.cfg["run"]["engineer"]["engineers_per_machine"]
        names += ["machine_engineers"] if per_machine else []
        names += ["data_mask"] if job["hide"] else []
        names += ["continue_from"] if job["continue_from"] else []
        names += ["explorer_export"] if job["explorer"] else []
        if "agents" in job["arms"]:
            roles = self.cfg["agents"]["roles"]
            role_llms = [
                v if isinstance(v, str) else v.get("llm", team["llm"])
                for v in self.cfg["agents"].get("role_llm", {}).values()
                if v
            ]
            names += [team["llm"], *role_llms, *team["features"]]
            names += [tool for role in team["roles"] for tool in roles[role]]
            names += ["library_tool"] if "tool_library" in team["features"] else []
        return list(dict.fromkeys(names))

    def provenance(
        self, features: dict[str, str], carried: dict[str, Any]
    ) -> dict[str, Any]:
        """What made this job: resolved config, code version, features, machine, and
        the job it continues (``count_from_h``: where that job ended, hours) or the
        stopped job it resumes (and which code ran which fab days)."""
        started = datetime.now(UTC).isoformat(timespec="seconds")
        out = {"job_id": self.job_id, "config": self.cfg, "code_version": self.code}
        out |= {"features": features, "machine": platform.machine()}
        out |= {"started_utc": started, "llm_url": provider_url(self.cfg["agents"])}
        out |= gpu.provenance(self.cfg["agents"])  # gpu_fit: the runtime's GPU
        out |= {k: v for k, v in carried.items() if k != "from_folder"}  # a VM path
        return out  # llm_url: never the token

    def carried(self) -> dict[str, Any]:
        """The job this one continues: a finished one (where it ended, h, and its
        settings in today's form) or a stopped one it resumes from each arm's last
        save. The folder is found here, in the job's process: forked
        arms never search the results roots."""
        earlier = self.cfg["run"]["job"]["continue_from"]
        if not earlier:
            return {"continued_from": None, "count_from_h": None, "settings_mapped": []}
        try:  # an older run stays under an earlier results root
            folder = find(f"runs/{earlier}", self.folder.parents[1])
        except FileNotFoundError as err:
            raise ValueError(f"continue_from {earlier!r}: {err}") from err
        arms = self.cfg["run"]["job"]["arms"]
        prov = json.loads((folder / "provenance.json").read_text())
        before, mapped = _in_todays_form(prov["config"], self.cfg)
        finished = (folder / "score.json").exists()
        if (
            finished
            and not before["fab"]["traces"]["enabled"]
            and self.cfg["fab"]["traces"]["enabled"]
        ):
            before["fab"]["traces"] = dict(self.cfg["fab"]["traces"])
            mapped.append("fab.traces enabled on continuation (task 052)")
        if finished:
            mapped += _new_timing(before, self.cfg)
        same = ("methods", "fab") + (() if finished else ("run.job",))
        changed = [k for k in same if _part(before, k) != _part(self.cfg, k)]
        if changed:
            raise ValueError(f"continue_from {earlier!r}: other {changed} settings")
        base = {"settings_mapped": mapped, "from_folder": str(folder)}
        if finished:
            if not all((folder / arm / "state.pkl").exists() for arm in arms):
                raise ValueError(f"continue_from {earlier!r}: no finished {arms} there")
            truth = json.loads((folder / arms[0] / "sealed" / "truth.json").read_text())
            return base | {
                "continued_from": earlier,
                "count_from_h": truth["horizon_h"],
            }
        last = {arm: saves.latest(folder / arm) for arm in arms}
        if not all(last.values()):
            raise ValueError(f"continue_from {earlier!r}: not finished, no day saves")
        versions = prov.get("code_versions") or {earlier: prov["code_version"]}
        return base | {
            "continued_from": prov["continued_from"],
            "count_from_h": prov["count_from_h"],
            "resumed_from": earlier,
            "resumed_at_h": {arm: saves.hour(save) for arm, save in last.items()},
            "code_versions": versions | {self.job_id: self.code},
        }

    def run(self) -> dict[str, Any]:
        """Run (or reuse) the job; return the scorer's result."""
        root = self.folder.parents[1]  # a finished run moves to the share
        done = find(f"runs/{self.job_id}/score.json", root, missing_ok=True)
        if done.exists():
            if self.cfg["run"]["job"]["explorer"]:
                if not (done.parent / "explorer_run.json").exists():
                    REGISTRY["explorer_export"]().write(done.parent)
            return json.loads(done.read_text())
        job = self.cfg["run"]["job"]
        engineers = self.cfg["run"]["engineer"]["engineers_per_machine"]
        if "human" in job["arms"] and engineers < 1:
            raise ValueError(f"human mode: engineers_per_machine {engineers} < 1")
        rankers = sorted(n for n, c in REGISTRY.items() if issubclass(c, Ranker))
        if job["ranker"] not in rankers:  # WM1 was removed (one world model)
            raise ValueError(f"ranker {job['ranker']!r}: use one of {rankers}")
        features = check(self.plugins(), job["dev"])
        carried = self.carried()
        warm_up()
        self._fresh_folder()
        with (self.folder / "provenance.json").open("x") as handle:
            prov = self.provenance(features, carried)
            json.dump(prov, handle, indent=1, allow_nan=False)
        events = EventLog(self.folder)
        if carried.get("resumed_from"):  # its log starts as the stopped job's did
            saves.carry_log(Path(carried["from_folder"]), events, job["arms"])
        parallel = (
            job.get("parallel_arms", True)
            and len(job["arms"]) > 1
            and not mp.current_process().daemon
        )
        with saves.stop_on_sigterm(self.folder):
            if parallel:
                args = (self.cfg, self.folder, carried, self.tables, events)
                ended = run_arms_parallel(*args)
            else:
                tables = self.tables or load_tables(self.cfg["adapters"])
                ended = {
                    arm: execute_arm(
                        self.cfg, self.folder, carried, arm, events, tables
                    )
                    for arm in job["arms"]
                }
        events.close()
        if any(at_h is not None for at_h in ended.values()):  # never scored or reused
            return {"stopped": saves.mark_stopped(self.folder, job["arms"], self.code)}
        arms = {arm: load_arm_truth(self.folder / arm, carried) for arm in job["arms"]}
        result = score_job(events.events, arms, self.cfg["costs"], job["reference"])
        with done.open("x") as handle:
            json.dump(result, handle, allow_nan=False)
        saves.drop(self.folder, job["arms"])
        if job["explorer"]:
            REGISTRY["explorer_export"]().write(self.folder)
        return result

    def _fresh_folder(self) -> None:
        """Move an unfinished attempt's files to ``attempts/<UTC time>/`` (a ``STOP``
        asked before the start stays: each arm then stops at its first day save)."""
        stale = []
        if self.folder.exists():
            keep = ("attempts", saves.STOP)
            stale = [p for p in self.folder.iterdir() if p.name not in keep]
        if stale:
            stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
            old = self.folder / "attempts" / stamp
            old.mkdir(parents=True)
            for path in stale:
                shutil.move(path, old / path.name)
        self.folder.mkdir(parents=True, exist_ok=True)
