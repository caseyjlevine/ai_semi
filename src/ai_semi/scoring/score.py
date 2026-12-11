"""Scorer: each arm's counts against the sealed truth (simulation only).

A fault's count is the wafers through its culprit from the first changed wafer until
the first inspection request on the culprit at or after onset (rank 1
alone does not stop it), cut off where the fault ended (an engineer repair, the status
quo's repair after sort, or the run's end; the lot then on the culprit finishes with
the fault). Arms are paired by fault key (segment, plan kind, occurrence), since a
repair moves a segment's later faults.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from ai_semi.scoring.money import cost_basis, saving
from ai_semi.types import FAULT_FOUND

ENTITY_COLUMN = {
    "etch_chamber": ("chamber", "etch_end_h"),
    "dep_tool": ("dep_tool", "dep_end_h"),
    "scanner": ("scanner", "litho_end_h"),
    # A gauge changes readings, not wafers: the wafers it misread, when it read them.
    "metrology_tool": ("affected_gauge", "affected_reading_h"),
}
READING_ONLY = ("metrology_tool",)
HOURS_PER_WEEK = 168.0
REPAIR_KIND = {"engineer": "repair", "sort": "sort_repair"}


def keyed_faults(faults: list[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    """Faults by (segment, plan kind, occurrence), the key paired arms share."""
    out, seen = {}, {}
    for f in faults:
        base = (f["segment"], f["plan_kind"])
        seen[base] = seen.get(base, -1) + 1
        out[(*base, seen[base])] = f
    return out


def top_timeline(events: list[dict[str, Any]]) -> list[tuple[float, str | None]]:
    """(time, rank-1 entity or None) at each change of an arm's lead list."""
    out = []
    for e in events:
        if e["kind"] == "leads":
            ranked = e["data"]["ranked"]
            top = ranked[0]["entity_id"] if ranked else None
            if not out or out[-1][1] != top:
                out.append((e["t_h"], top))
    return out


def first_inspection_h(
    events: list[dict], entity: str, start_h: float, end_h: float
) -> float | None:
    """First time in [start, end] an inspection of ``entity`` was requested or began
    (begun covers a request sent earlier, or logged in the job this one continues)."""
    return min(
        (
            e["t_h"]
            for e in events
            if e["kind"] in ("request", "action")
            and e["data"]["kind"] == "inspect"
            and e["data"]["entity_id"] == entity
            and start_h <= e["t_h"] <= end_h
        ),
        default=None,
    )


def times_through(wafers: pd.DataFrame, entity_type: str, entity_id: str) -> np.ndarray:
    """When each wafer went through (or was misread by) the entity, hours."""
    column, time_col = ENTITY_COLUMN.get(entity_type, (None, None))
    if column not in wafers or time_col not in wafers:
        return np.array([])
    return np.sort(wafers.loc[wafers[column] == entity_id, time_col].to_numpy(float))


def last_touched_h(wafers: pd.DataFrame, fault: dict) -> float:
    """When the culprit ran its last wafer the fault changed (-inf if none), hours."""
    column, time_col = ENTITY_COLUMN.get(fault["entity_type"], (None, None))
    if "event_ids" not in wafers or column not in wafers or time_col not in wafers:
        return -math.inf
    mine = wafers["event_ids"].map(lambda ids: fault["event_id"] in json.loads(ids))
    times = wafers.loc[mine & (wafers[column] == fault["entity_id"]), time_col]
    return float(times.max()) if len(times) else -math.inf


def window(
    fault: dict, events: list[dict], wafers: pd.DataFrame, horizon_h: float
) -> tuple[dict, list[float], bool]:
    """One fault's counting window, its counted times, and whether a lead found it
    (``stop_kind`` "lead": an inspection of the culprit requested or begun)."""
    entity, onset = fault["entity_id"], fault["onset_h"]
    end = fault["end_h"] if fault["end_h"] is not None else horizon_h
    lead_h = first_inspection_h(events, entity, onset, end)
    stop = end if lead_h is None else min(lead_h, end)
    if lead_h is None:  # a lot on the culprit when its repair began ran on with it
        stop = max(stop, float(np.nextafter(last_touched_h(wafers, fault), math.inf)))
    hit = fault["first_affected_h"]
    start = stop if hit is None else min(hit, stop)
    times = times_through(wafers, fault["entity_type"], entity)
    counted = times[(times >= start) & (times < stop)]
    sorted_h = fault["first_sorted_h"]
    out = {
        "entity_ids": [entity],
        "onset_h": onset,
        "start_h": start,
        "first_hit_h": hit,
        "stop_h": stop,
        "stop_kind": "lead"
        if lead_h is not None
        else REPAIR_KIND.get(fault["repaired_by"], "run_end"),
        "sorted_h": sorted_h,
        "sort_delay_h": None if sorted_h is None or hit is None else sorted_h - hit,
        "counted": int(len(counted)),
        "before_hit": int(((times >= onset) & (times < start)).sum()),
        "after_hit": int(((times >= stop) & (times < end)).sum()),
        "count_kind": "reading" if fault["entity_type"] in READING_ONLY else "wafer",
    }
    return out, counted.tolist(), lead_h is not None


def by_week(times_h: list[float], horizon_h: float) -> list[int]:
    """Counts per week of the run."""
    weeks = [0] * max(math.ceil(horizon_h / HOURS_PER_WEEK), 1)
    for t in times_h:
        weeks[min(int(t // HOURS_PER_WEEK), len(weeks) - 1)] += 1
    return weeks


def false_episodes(
    timeline: list, faults: list[dict[str, Any]], horizon_h: float
) -> list[float]:
    """Start times of rank-1 episodes naming no culprit of a fault active then."""
    out = []
    for t, top in timeline:
        live = {
            f["entity_id"]
            for f in faults
            if f["onset_h"] <= t < (f["end_h"] or horizon_h)
        }
        if top is not None and top not in live:
            out.append(t)
    return out


def score_arm(
    events: list[dict], truth: dict, wafers: pd.DataFrame, keys: list[tuple]
) -> dict[str, Any]:
    """One arm's ArmScore (per-fault lists in ``keys`` order) and its cost basis."""
    horizon, timeline = truth["horizon_h"], top_timeline(events)
    mine = keyed_faults(truth["events"])
    score = {k: [] for k in ("wafers", "detected", "ended_early", "end_h", "windows")}
    lost = []
    for key in keys:
        fault = mine.get(key)
        if fault is None:
            for name in score:
                score[name].append(None)
            continue
        win, counted, found = window(fault, events, wafers, horizon)
        lost += counted
        score["wafers"].append(win["counted"])
        score["detected"].append(found)
        score["ended_early"].append(not found and fault["repaired_by"] == "engineer")
        score["end_h"].append(fault["end_h"])
        score["windows"].append(win)
    wrong = [
        e["t_h"]
        for e in events
        if e["kind"] == "verdict" and e["data"]["verdict"] != FAULT_FOUND
    ]
    false = false_episodes(timeline, truth["events"], horizon)
    score |= {
        "lost_t_h": sorted(lost),
        "wrong_inspections": len(wrong),
        "wrong_by_week": by_week(wrong, horizon),
    }
    score |= {"false_leads": len(false), "false_by_week": by_week(false, horizon)}
    return score | {"_basis": cost_basis(events, truth, wafers)}


def truth_view(truth: dict, wafers: pd.DataFrame, extra: list[dict]) -> dict[str, Any]:
    """The page's Truth: the reference arm's faults, then those only other arms had."""
    faults = truth["events"] + extra
    lost = []
    by_id = {f["event_id"]: f for f in truth["events"]}
    for w in wafers[wafers["lost_to_fault"]].itertuples():
        ids = [by_id[i] for i in json.loads(w.event_ids) if i in by_id]
        if ids:
            lost.append(
                {
                    "entity_id": ids[0]["entity_id"],
                    "t_h": getattr(w, ENTITY_COLUMN[ids[0]["entity_type"]][1]),
                }
            )
    return {
        "faults": [
            {
                "entity_id": f["entity_id"],
                "type": f["fault_type"],
                "onset_h": f["onset_h"],
                "first_hit_h": f["first_affected_h"],
                "end_h": f["end_h"],
                "sort_h": f["first_sorted_h"],
                "size_nm": f["params"]["size_nm"],  # read results by size
            }
            for f in faults
        ],
        "culprits": sorted({f["entity_id"] for f in faults}),
        "lost": sorted(lost, key=lambda x: x["t_h"]),
        "mix_switch_h": [s["switch_h"] for s in truth["segments"]],
        "segments": [
            {k: s[k] for k in ("k", "start_h", "end_h", "scenario")}
            for s in truth["segments"]
        ],
    }


def score_job(
    events: list[dict],
    arms: dict[str, tuple[dict, pd.DataFrame]],
    table: dict,
    reference: str = "status_quo",
) -> dict[str, Any]:
    """Score every arm of a job; price each against the status-quo arm.

    Args:
        events: The job's event log (all arms).
        arms: Arm name -> (its sealed truth.json, its wafers table).
        table: ``costs.toml`` (inspection table, wafer costs).
        reference: The waiting-for-sort arm.

    Returns:
        ``score`` (ArmScore per arm), ``money_note`` and ``truth``.
    """
    ref = reference if reference in arms else next(iter(arms))
    keyed = {arm: keyed_faults(truth["events"]) for arm, (truth, _) in arms.items()}
    keys = list(keyed[ref])
    extra = []
    for arm in arms:
        for key, fault in keyed[arm].items():
            if key not in keys:
                keys.append(key)
                extra.append(fault)
    scores = {
        arm: score_arm([e for e in events if e["arm"] == arm], truth, wafers, keys)
        for arm, (truth, wafers) in arms.items()
    }
    note = {"wafer_cost_usd": table["wafer_costs_usd"][0], "down_share": {}}
    for arm, score in scores.items():
        score["saving"], down = saving(
            score, scores.get(reference), table, arm == reference, keys
        )
        note["down_share"] = down if arm == ref else note["down_share"]
    for score in scores.values():
        del score["_basis"]
    truth = truth_view(*arms[ref], extra) | {"arm": ref}  # whose fab truth describes
    return {"score": scores, "money_note": note, "truth": truth}
