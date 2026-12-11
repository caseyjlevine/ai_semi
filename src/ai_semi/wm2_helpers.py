"""Stateless helpers for ``WM2Ranker``: entity lookup, mitigations, and metrology."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from ai_semi.methods.helpers import choose_wafers, pick_wafers, value_columns
from ai_semi.released import ReleasedTables
from ai_semi.types import Request

MODELLED = ("etch_chamber", "dep_tool", "scanner", "metrology_tool")
ENTITY_SOURCES = (
    ("sensor", "chamber_id", "etch_chamber"),
    ("litho", "scanner_id", "scanner"),
    ("metrology", "metrology_tool_id", "metrology_tool"),
    ("dep", "tool_id", "dep_tool"),
)
MAD_TO_SD = 1.4826


def known_entities(tables: ReleasedTables) -> list[str]:
    """Sorted entity IDs seen across released tables."""
    return sorted(
        {
            str(x)
            for src, col, _ in ENTITY_SOURCES
            if not tables.table(src).empty and col in tables.table(src)
            for x in tables.table(src)[col].unique()
        }
    )


def infer_entity_type(tables: ReleasedTables, entity_id: str) -> str:
    """Infer an entity's type from released tables ('' if unknown)."""
    for source, col, kind in ENTITY_SOURCES:
        frame = tables.table(source)
        if (
            not frame.empty
            and col in frame
            and (frame[col].astype(str) == entity_id).any()
        ):
            return kind
    hist = tables.table("lot_history")
    if not hist.empty:
        for step, col, kind in (
            ("etch", "chamber_id", "etch_chamber"),
            ("litho", "chamber_id", "scanner"),
            ("dep", "tool_id", "dep_tool"),
        ):
            sub = hist[hist["step"] == step]
            if len(sub) and (sub[col].astype(str) == entity_id).any():
                return kind
    return ""


def _spec_threshold(spec: dict[str, Any]) -> float:
    """The spec's half width as a fraction of its target (deviations are fractions)."""
    lo, hi = spec["cd_limits_nm"]
    return (hi - lo) / 2.0 / spec["cd_target_nm"]


def _zscore(arr: np.ndarray) -> np.ndarray:
    sd = float(np.std(arr))
    return (arr - float(np.mean(arr))) / sd if sd > 1e-9 else np.zeros_like(arr)


def link_specs(model: Any, tables: ReleasedTables, fab: dict, min_n: int) -> None:
    """Set ``depth_link`` and ``cd_link`` thresholds on ``model.fab`` once ready."""
    if model is None:
        return
    spec, products = fab["spec"], list(fab["products"])
    depth = tables.depth()
    depth_link = model.fab.depth_link
    if len(depth) >= min_n:
        depth_link = {p: _spec_threshold(spec) for p in products}
    adi = tables.view("adi_cd")
    cd_link = model.fab.cd_link
    if len(adi) >= min_n:
        cd_link = {p: _spec_threshold(spec) for p in products}
    model.fab = dataclasses.replace(model.fab, depth_link=depth_link, cd_link=cd_link)


def choose_mitigation(
    model: Any,
    frames: dict[str, pd.DataFrame],
    now_h: float,
    r: Request,
    inspect_h: float,
    wafer_usd: float,
    tool_hour_usd: float,
) -> str:
    """Choose ``none``, ``hold`` or ``reroute`` during an inspection of ``r``."""
    hold_val = r.p_real * r.wafers_at_risk * wafer_usd - inspect_h * tool_hour_usd
    if model is None or not model.fitted(now_h):
        return "hold" if hold_val >= 0.0 else "none"
    if r.entity_type not in ("etch_chamber", "dep_tool", "scanner"):
        return "none"
    lost_none = model.wafers_lost(frames, now_h, r.entity_id, r.entity_type, "none")
    lost_hold = model.wafers_lost(
        frames, now_h, r.entity_id, r.entity_type, "hold", inspect_h
    )
    lost_rr = model.wafers_lost(
        frames, now_h, r.entity_id, r.entity_type, "reroute", inspect_h
    )
    rr_gain_usd = (lost_hold - lost_rr) * wafer_usd
    rr_direct_usd = (
        r.p_real * (lost_none - lost_rr) * wafer_usd - 0.5 * inspect_h * tool_hour_usd
    )
    if lost_hold - lost_rr > 1e-4 and (
        hold_val + rr_gain_usd >= 0.0 or rr_direct_usd >= 0.0
    ):
        return "reroute"
    return "hold" if hold_val >= 0.0 else "none"


def cleanable_requests(
    model: Any,
    tables: ReleasedTables,
    frames: dict[str, pd.DataFrame],
    now_h: float,
    blocked: dict[str, float],
    clean_h: float,
    wafer_usd: float,
    tool_hour_usd: float,
) -> list[Request]:
    """Suggest ``wet_clean`` on a recently-cleared chamber with cleanable drift."""
    out = []
    for eid, until_h in blocked.items():
        if until_h <= now_h or infer_entity_type(tables, eid) != "etch_chamber":
            continue
        saved = model.wafers_lost(
            frames, now_h, eid, "etch_chamber", "none"
        ) - model.wafers_lost(frames, now_h, eid, "etch_chamber", "wet_clean")
        if saved * wafer_usd >= clean_h * tool_hour_usd and saved >= 2.0:
            out.append(
                Request(
                    "wet_clean",
                    "etch_chamber",
                    eid,
                    1.0,
                    saved,
                    evidence={"hours": clean_h, "rule": "wm2_clean"},
                )
            )
    return out


def select_metrology_chamber(
    model: Any,
    tables: ReleasedTables,
    frames: dict[str, pd.DataFrame],
    now_h: float,
    sensor: pd.DataFrame,
    inspect_h: float,
) -> str:
    """Select the etch chamber with highest WM2 uncertainty x recent wafer rate."""
    recent = sensor[sensor["known_at_h"] > now_h - 24.0]
    recent = sensor if recent.empty else recent
    depth = tables.depth()
    unmeasured = (
        recent[~recent["wafer_uid"].isin(depth["wafer_uid"])] if len(depth) else recent
    )
    pool = unmeasured if len(unmeasured) else recent
    counts = pool.groupby("chamber_id").size()
    if not model.fitted(now_h):
        return str(counts.idxmax())
    unc = model.summary(frames, now_h, inspect_h).get("chamber_uncertainty", {})
    best_c, best_score = "", -1.0
    for chamber, n_wafers in counts.items():
        c = str(chamber)
        info = unc.get(c, {"spread": 0.01, "wph": float(n_wafers) / 24.0})
        score = (info["spread"] + 1e-4) * max(info["wph"], float(n_wafers) / 24.0)
        if score > best_score:
            best_c, best_score = c, score
    return best_c


def select_metrology_wafers(
    model: Any,
    tables: ReleasedTables,
    frames: dict[str, pd.DataFrame],
    now_h: float,
    chamber: str,
    sensor: pd.DataFrame,
    recent: pd.DataFrame,
    k: int,
) -> list[str]:
    """Pick ``k`` recent wafers combining WM2 ensemble disagreement and GP-EI."""
    depth = tables.depth()
    if not model.fitted(now_h):
        return pick_wafers(sensor, depth, recent, k)
    cand = (
        recent[~recent["wafer_uid"].isin(depth["wafer_uid"])] if len(depth) else recent
    )
    if cand.empty:
        return []
    spread = model.wafer_uncertainty(frames, now_h, chamber, cand)
    cols = value_columns(sensor)
    shift = np.zeros(len(cand))
    if cols:
        x = cand[cols].to_numpy(float)
        med, sd = np.nanmedian(x, axis=0), np.nanstd(x, axis=0) + 1e-6
        shift = np.linalg.norm((x - med) / sd, axis=1)
    if len(depth) >= 2 and cols:
        seen = depth.merge(sensor[["wafer_uid", *cols]], on="wafer_uid").tail(300)
        if len(seen) >= 2:
            ei_order = choose_wafers(
                seen[cols].to_numpy(float),
                seen["depth_resid"].abs().to_numpy(float),
                cand[cols].to_numpy(float),
                len(cand),
            )
            ranks = np.zeros(len(cand))
            ranks[ei_order] = np.linspace(1.0, 0.0, len(cand))
            shift = _zscore(shift) + ranks
    score = _zscore(spread) + 0.35 * _zscore(shift)
    picks = np.argsort(-score, kind="stable")[: min(k, len(cand))]
    return cand["wafer_uid"].iloc[picks].tolist()
