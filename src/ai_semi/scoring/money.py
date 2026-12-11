"""Dollars: each arm's cost and its saving against waiting for sort.

An arm's cost is the wafers the scorer counts (through a faulty machine until its first
inspection request; nothing after it is a cost of waiting), the wafers
wrongly held machines would have run, and every inspection (tool down time, SEM, FIB,
destroyed wafers, engineer hours; one investigation per fault found at sort).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ai_semi.types import FAULT_FOUND

INSPECTION_KIND = {
    "etch_chamber": "chamber",
    "scanner": "scanner",
    "metrology_tool": "gauge",
    "dep_tool": "dep_tool",
    "supplier": "material",
    "product": "material",
}
LEVELS = ("low", "high")
COLUMN = {"etch_chamber": "chamber", "dep_tool": "dep_tool", "scanner": "scanner"}


def throughput_wph(
    wafers: pd.DataFrame, entity_type: str, entity_id: str, horizon_h: float
) -> float:
    """An entity's mean wafers an hour over the run (0 if it runs no wafers)."""
    column = COLUMN.get(entity_type)
    if column is None or column not in wafers:
        return 0.0
    return float((wafers[column] == entity_id).sum()) / max(horizon_h, 1e-9)


def _entity(data: dict, requests: dict[int, dict]) -> tuple[str, str]:
    """An action's or verdict's own entity (logged since Nov 18: its request may be in
    the job this one continues), else its request's."""
    r = data if data.get("entity_type") else requests.get(data["request_id"], {})
    return r.get("entity_type", ""), r.get("entity_id", "")


def cost_basis(events: list[dict], truth: dict, wafers: pd.DataFrame) -> dict[str, Any]:
    """An arm's inspections (kind, throughput) and wrongly held wafers."""
    horizon = truth["horizon_h"]
    requests = {
        e["data"]["request_id"]: e["data"] for e in events if e["kind"] == "request"
    }
    verdicts = {
        e["data"]["request_id"]: e["data"] for e in events if e["kind"] == "verdict"
    }
    items = []
    for verdict in verdicts.values():
        entity_type, entity_id = _entity(verdict, requests)
        kind = INSPECTION_KIND.get(entity_type, "chamber")
        items.append(
            {
                "kind": kind,
                "wph": throughput_wph(wafers, entity_type, entity_id, horizon),
            }
        )
    for f in truth["events"]:
        if f["repaired_by"] == "sort":
            wph = throughput_wph(wafers, f["entity_type"], f["entity_id"], horizon)
            items.append({"kind": INSPECTION_KIND[f["entity_type"]], "wph": wph})
    held = 0.0
    for e in events:
        d = e["data"]
        if (
            e["kind"] != "action"
            or d["kind"] != "hold"
            or verdicts.get(d["request_id"], {}).get("verdict") == FAULT_FOUND
        ):
            continue
        wph = throughput_wph(wafers, *_entity(d, requests), horizon)
        held += (d["until_h"] - e["t_h"]) * wph
    return {"inspections": items, "held_wafers": held}


def inspection_usd(
    items: list[dict], table: dict, level: str, wafer_usd: float
) -> tuple[float, float]:
    """Total inspection dollars and the tool-down part, at the low or high end."""
    k = LEVELS.index(level)
    rates = table["rates"]
    sem, fib, engineer = (
        rates["sem_usd_per_h"][k],
        rates["fib_usd_per_sample"][k],
        rates["engineer_usd_per_h"][k],
    )
    total = down = 0.0
    for item in items:
        part = table["inspection"][item["kind"]]
        down_rate = sem if item["kind"] == "gauge" else item["wph"] * wafer_usd
        down += part["down_h"][k] * down_rate
        total += (
            part["down_h"][k] * down_rate
            + part["sem_h"][k] * sem
            + part["fib_samples"][k] * fib
        )
        total += (
            part["wafers_destroyed"][k] * wafer_usd + part["engineer_h"][k] * engineer
        )
    return total, down


def arm_cost_usd(score: dict, table: dict, level: str, wafer_usd: float) -> float:
    """The scorer's counted wafers (gauge readings excluded) and wrongly held wafers at
    the wafer cost, plus inspections."""
    lost = sum(
        w or 0
        for w, win in zip(score["wafers"], score["windows"], strict=True)
        if win and win["count_kind"] == "wafer"
    )
    basis = score["_basis"]
    return (lost + basis["held_wafers"]) * wafer_usd + inspection_usd(
        basis["inspections"], table, level, wafer_usd
    )[0]


def _cause(score: dict, reference: dict, i: int) -> str:
    if reference["windows"][i] is None:
        return "only_in_this_run"
    if score["windows"][i] is None:
        return "only_in_status_quo"
    if score["detected"][i]:
        return "detected"
    return "ended_early" if score["ended_early"][i] else "not_detected"


def saving(
    score: dict,
    reference: dict | None,
    table: dict,
    is_reference: bool,
    keys: list[tuple],
) -> tuple[dict, dict]:
    """The contract's ``saving`` for one arm, and its inspections' down-time share.

    Returns:
        (saving, {"low", "high"} share of inspection dollars that is tool down time).
    """
    low_usd, high_usd = table["wafer_costs_usd"]
    share = {}
    for level in LEVELS:
        total, down = inspection_usd(
            score["_basis"]["inspections"], table, level, low_usd
        )
        share[level] = down / total if total else 0.0
    cost = {level: arm_cost_usd(score, table, level, low_usd) for level in LEVELS}
    if is_reference:
        return {"reference": True, "cost": cost}, share
    if reference is None:
        return {"priced": False, "why": "no status-quo arm in this job"}, share
    grid = {
        level: {
            f"{w:.0f}": arm_cost_usd(reference, table, level, w)
            - arm_cost_usd(score, table, level, w)
            for w in (low_usd, high_usd)
        }
        for level in LEVELS
    }
    unearned, first = {}, 0.0
    for i, key in enumerate(keys):
        usd = ((reference["wafers"][i] or 0) - (score["wafers"][i] or 0)) * low_usd
        if (reference["windows"][i] or score["windows"][i] or {}).get(
            "count_kind"
        ) == "reading":
            usd = 0.0
        first += usd if key[1] == "first" else 0.0
        cause = _cause(score, reference, i)
        if cause != "detected" and usd:
            unearned[cause] = unearned.get(cause, 0.0) + usd
    saved = {level: grid[level][f"{low_usd:.0f}"] for level in LEVELS}
    return {
        "saved": saved,
        "cost": cost,
        "grid": grid,
        "first_faults": first,
        "unearned": unearned,
    }, share
