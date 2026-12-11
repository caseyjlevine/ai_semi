"""ExplorerExport: the explorer page's run file (``explorer_run/2``), after scoring.

It reads five inputs from the job folder (the event log, the scorer's result with its
truth, the provenance and the rows file) and copies events verbatim, so a new
plug-in's events reach the page with no change here. Data samples are capped per
machine and source, and the file under 15 MB.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ai_semi.config import ROOT, load
from ai_semi.context import EventLog
from ai_semi.interfaces import Plugin

SCHEMA = "explorer_run/2"
UNITS = {"_h": "h", "_usd": "USD", "_s": "s", "_frac": "fraction", "_mb": "MB"}
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_ROWS = 100
# A row belongs to the machine that made or measured it (first match).
ENTITY_KEYS = ("metrology_tool_id", "scanner_id", "chamber_id", "tool_id")


def row_entity(values: dict[str, Any]) -> str:
    """The machine a row belongs to ("line" for rows of no machine, such as sort)."""
    return next((values[k] for k in ENTITY_KEYS if values.get(k)), "line")


def data_samples(
    path: Path, arm: str, max_rows: int = MAX_ROWS
) -> dict[str, dict[str, list]]:
    """At most ``max_rows`` rows per entity and source, spread evenly in time order.

    Args:
        path: The job's ``rows.jsonl.gz``.
        arm: Whose released rows to sample.
        max_rows: Cap per (entity, source).

    Returns:
        entity id -> source -> list of ``{"t_h", "values"}``.
    """
    groups: dict[tuple[str, str], list] = defaultdict(list)
    with gzip.open(path, "rt") as handle:
        for line in handle:
            row = json.loads(line)
            if row.pop("arm") == arm:
                source, t_h = row.pop("source"), row.pop("known_at_h")
                groups[(row_entity(row), source)].append((t_h, row))
    out: dict[str, dict[str, list]] = defaultdict(dict)
    for (entity, source), rows in sorted(groups.items()):
        rows.sort(key=lambda r: r[0])
        keep = np.unique(
            np.linspace(0, len(rows) - 1, min(max_rows, len(rows))).round().astype(int)
        )
        out[entity][source] = [{"t_h": rows[i][0], "values": rows[i][1]} for i in keep]
    return dict(out)


def model_claims(events: list[dict]) -> dict[str, Any]:
    """Model claims by kind: learned, by class; statistics; unknown (made before kinds
    were recorded); and where their fits ran. A continued run's re-logs and the
    monitors' copies, which fit nothing, are left out."""
    out = {"claims": 0, "learned": {}, "statistic": 0, "unknown": 0}
    out |= {"fitted_on_gpu": 0, "fitted_on_vm": 0}
    for e in events:
        data = e.get("data") or {}
        model = data.get("model")
        model = {"kind": "unknown"} if model is True else model  # an older run's claim
        copy = data.get("carried") or str(data.get("role", "")).startswith("monitor:")
        if e["kind"] != "claim" or not isinstance(model, dict) or copy:
            continue
        out["claims"] += 1
        if model["kind"] == "learned":
            out["learned"][model["class"]] = out["learned"].get(model["class"], 0) + 1
        else:
            out["statistic" if model["kind"] == "statistic" else "unknown"] += 1
        if model.get("gpu") is not None:
            out["fitted_on_gpu" if model["gpu"] else "fitted_on_vm"] += 1
    return out


def model_words(counts: dict[str, Any]) -> str:
    """:func:`model_claims` as one line."""
    if not counts["claims"]:
        return "model claims: none"
    learned = sorted(counts["learned"].items(), key=lambda kv: (-kv[1], kv[0]))
    names = ", ".join(f"{name} {n}" for name, n in learned)
    parts = [
        f"{sum(counts['learned'].values())} learned" + (f" ({names})" * bool(names))
    ]
    stats = counts["statistic"]
    parts.append(f"{stats} statistic{'s' * (stats != 1)}")
    parts += [f"{counts['unknown']} from before task 050"] * bool(counts["unknown"])
    gpu, vm = counts["fitted_on_gpu"], counts["fitted_on_vm"]
    return f"model claims: {', '.join(parts)}; fits: {gpu} on the GPU, {vm} on the VM"


def fit_size(
    build: Callable[[int], dict],
    max_rows: int = MAX_ROWS,
    max_bytes: int = MAX_FILE_BYTES,
) -> str:
    """JSON of ``build(rows)``, halving the sample cap until it fits ``max_bytes``.

    Raises:
        ValueError: Still too large with no data samples.
    """
    rows = max_rows
    while True:
        text = json.dumps(build(rows), allow_nan=False, separators=(",", ":"))
        size = len(text.encode())
        if size <= max_bytes:
            return text
        if rows == 0:
            raise ValueError(
                f"run file is {size} bytes without data samples; limit {max_bytes}"
            )
        rows //= 2


def clean(value: Any) -> Any:
    """NaN and infinities become null, at any depth (the page's JSON rule)."""
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean(v) for v in value]
    return value


def flat(table: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested config tables as dotted keys."""
    out = {}
    for key, value in table.items():
        if isinstance(value, dict):
            out |= flat(value, f"{prefix}{key}.")
        else:
            out[f"{prefix}{key}"] = value
    return out


def inputs(config: dict[str, dict]) -> list[dict[str, Any]]:
    """The Inputs tab: one group per config file; each setting with its default."""
    groups = []
    for name, table in config.items():
        default = flat(load(name))
        fields = []
        for key, value in flat(table).items():
            unit = next((u for end, u in UNITS.items() if key.endswith(end)), None)
            changed = json.dumps(value) != json.dumps(default.get(key))
            fields.append(
                {"key": key, "value": value, "unit": unit}
                | {"default": default.get(key), "changed": changed}
            )
        groups.append({"id": name, "title": f"{name}.toml", "fields": fields})
    return groups


class ExplorerExport(Plugin):
    """Writes ``explorer_run.json`` into a finished job's folder (one file per job).

    Args:
        max_rows: Data-sample cap per (machine, source).
    """

    name = "explorer_export"

    def __init__(self, max_rows: int = MAX_ROWS) -> None:
        self.max_rows = max_rows

    def write(self, folder: Path) -> Path:
        """Build the run file from the job folder; return its path."""
        folder = Path(folder)
        provenance = json.loads((folder / "provenance.json").read_text())
        score_file = folder / "score.json"
        result = json.loads(score_file.read_text()) if score_file.exists() else {}
        events = EventLog.read(folder / "events.jsonl")
        doc = {
            "schema": SCHEMA,
            "meta": self.meta(provenance),
            "entities": next(
                (e["data"]["entities"] for e in events if e["kind"] == "start"), []
            ),
            "inputs": inputs(provenance["config"]),
            "events": events,
            "model_claims": model_claims(events),  # the page's model line
        }
        doc |= {k: result[k] for k in ("score", "money_note", "truth") if k in result}
        rows = folder / "rows.jsonl.gz"
        arm = doc["meta"]["samples_arm"]  # arms differ only after a hold or repair

        def build(cap: int) -> dict:
            samples = data_samples(rows, arm, cap) if cap and rows.exists() else {}
            return clean(doc | {"data_samples": samples})

        text = fit_size(build, self.max_rows).replace(f"{ROOT}/", "")
        out = folder / "explorer_run.json"
        with out.open("x") as handle:
            handle.write(text)
        return out

    @staticmethod
    def meta(provenance: dict[str, Any]) -> dict[str, Any]:
        """Header facts from the provenance."""
        cfg = provenance["config"]
        job, team = cfg["run"]["job"], cfg["agents"]["team"]
        model = None
        if "agents" in job["arms"]:
            acfg = cfg["agents"]
            if team["llm"] == "stub":
                model = "stub"
            elif team["llm"] == "gemini":
                model = acfg.get("gemini", {}).get("model", "gemini")
            else:
                model = acfg["llm"]["model"]
        start = provenance.get("count_from_h") or 0.0
        return {
            "run_id": provenance["job_id"],
            "label": None,
            "arms": job["arms"],
            "scenario": job["scenario"],
            "seed": job["seed"],
            "model": model,
            "days": job["days"],
            "horizon_h": start + job["days"] * 24.0,
            "step_h": cfg["run"]["orchestrator"]["step_h"],
            "count_from_h": provenance.get("count_from_h"),
            "continued_from": provenance.get("continued_from"),
            "code_version": provenance["code_version"],
            # A resumed job's stopped job, its arms' save hours, h,
            # and the code each job ran (None on a job that never stopped)
            "resumed_from": provenance.get("resumed_from"),
            "resumed_at_h": provenance.get("resumed_at_h"),
            "code_versions": provenance.get("code_versions"),
            "samples_arm": "agents" if "agents" in job["arms"] else job["arms"][0],
        }
