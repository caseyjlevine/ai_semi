"""Shared analysis helpers: the window comparison, the GP-EI wafer chooser and the
wafer-map decoder (also bound into the agents' sandbox)."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.stats import norm

MIN_FLEET = 3  # entities needed before the fleet's median change is subtracted
MAX_SEEN = 300  # measured wafers the GP fits on (the most recent)
ID_COLUMNS = {"wafer_uid", "lot_id", "slot", "known_at_h", "end_h", "measured_h"}
MAP_SIZE = 32  # dies per side of a released wafer map
TRACE_SENSORS = (
    "rf_power_w",
    "chamber_pressure_mtorr",
    "gas_flow_sccm",
    "oes_endpoint_au",
    "wall_temp_c",
)
TRACE_STEPS = {"stabilize": (0, 20), "main_etch": (20, 75), "overetch": (75, 100)}
_TRACE_BYTES = 100 * 5 * 4
_TRACE_DIRS: list[str] = []
_TRACE_CUTOFF_H: float = math.inf
_TRACE_INDEX_CACHE: dict[str, tuple[int, list[str], list[float]]] = {}


def refresh_trace_index(dirs: Iterable[str]) -> None:
    """Incrementally parse newly appended ``index.jsonl`` lines per segment folder."""
    for folder in dirs:
        idx_path = os.path.join(folder, "index.jsonl")
        if not os.path.isfile(idx_path):
            continue
        size = os.path.getsize(idx_path)
        offset, uids, times = _TRACE_INDEX_CACHE.get(folder, (0, [], []))
        if size < offset:
            offset, uids, times = 0, [], []
        if size > offset:
            with open(idx_path, "rb") as handle:
                handle.seek(offset)
                chunk = handle.read(size - offset)
            end = chunk.rfind(b"\n")
            if end >= 0:
                for raw in chunk[:end].split(b"\n"):
                    if raw:
                        row = json.loads(raw)
                        uids.append(str(row["wafer_uid"]))
                        times.append(float(row["known_at_h"]))
                offset += end + 1
            _TRACE_INDEX_CACHE[folder] = (offset, uids, times)


def configure_traces(dirs: Iterable[str], cutoff_h: float | None = None) -> None:
    """Set active trace directories and ``known_at_h`` cutoff for ``load_traces``."""
    global _TRACE_DIRS, _TRACE_CUTOFF_H
    _TRACE_DIRS = [str(d) for d in dirs if d and os.path.isdir(d)]
    _TRACE_CUTOFF_H = math.inf if cutoff_h is None else float(cutoff_h)
    refresh_trace_index(_TRACE_DIRS)


def load_traces(
    wafer_uids: Iterable[str] | None = None,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Read 100-step x 5-sensor 1 Hz float32 etch traces up to ``trace_cutoff_h``.

    Args:
        wafer_uids: Sequence of ``wafer_uid`` strings (returns ``(N, 100, 5)`` float32
            array aligned to ``wafer_uids``, ``nan`` where absent), or ``None`` to
            return ``(uids_array, traces_N_100_5_f32)`` of all released traced wafers.
    """
    refresh_trace_index(_TRACE_DIRS)
    segs: list[tuple[np.ndarray, list[str]]] = []
    for folder in _TRACE_DIRS:
        f32_path = os.path.join(folder, "traces.f32")
        if folder not in _TRACE_INDEX_CACHE or not os.path.isfile(f32_path):
            continue
        _, uids, times = _TRACE_INDEX_CACHE[folder]
        max_n = min(len(uids), os.path.getsize(f32_path) // _TRACE_BYTES)
        if max_n <= 0:
            continue
        t_arr = np.asarray(times[:max_n], dtype=np.float64)
        valid_n = int(np.searchsorted(t_arr, _TRACE_CUTOFF_H, side="right"))
        if valid_n <= 0:
            continue
        mmap = np.memmap(f32_path, dtype=np.float32, mode="r", shape=(valid_n, 100, 5))
        segs.append((mmap, uids[:valid_n]))
    if wafer_uids is None:
        if not segs:
            return np.empty(0, dtype=object), np.empty((0, 100, 5), dtype=np.float32)
        all_u = np.asarray([u for _, us in segs for u in us], dtype=object)
        all_t = np.concatenate([np.array(m, dtype=np.float32) for m, _ in segs], axis=0)
        return all_u, all_t
    wanted = [str(u) for u in wafer_uids]
    out = np.full((len(wanted), 100, 5), np.nan, dtype=np.float32)
    if not wanted or not segs:
        return out
    lookup = {u: (si, ri) for si, (_, us) in enumerate(segs) for ri, u in enumerate(us)}
    by_seg: dict[int, tuple[list[int], list[int]]] = {}
    for pos, u in enumerate(wanted):
        hit = lookup.get(u)
        if hit is not None:
            dst, src = by_seg.setdefault(hit[0], ([], []))
            dst.append(pos)
            src.append(hit[1])
    for si, (dst, src) in by_seg.items():
        out[dst] = segs[si][0][src]
    return out


def decode_wafer_map(packed: bytes | str, size: int = MAP_SIZE) -> np.ndarray:
    """Inverse of ``adapters.small.pack_map`` (also takes the logs' hex text)."""
    raw = bytes.fromhex(packed) if isinstance(packed, str) else packed
    bits = np.unpackbits(np.frombuffer(raw, np.uint8))
    return bits[: size * size].reshape(size, size).astype(bool)


def lot_time(frame: pd.DataFrame) -> pd.Series:
    """Each row's lot time: its lot's first ``known_at_h`` in ``frame``, h. Windows
    split on it, so one lot never falls on both sides of a window edge."""
    return frame.groupby("lot_id")["known_at_h"].transform("min")


def value_columns(frame: pd.DataFrame) -> list[str]:
    """Numeric columns that are values, not IDs or times."""
    numeric = frame.select_dtypes("number").columns
    return [c for c in numeric if c not in ID_COLUMNS and not c.endswith("_h")]


def compare(
    frame: pd.DataFrame,
    entity_col: str,
    column: str,
    start_h: float,
    end_h: float,
    since_h: float | None = None,
    baseline_h: float = 168.0,
    min_n: int = 3,
) -> pd.DataFrame:
    """Each entity's change in ``column`` from its own earlier level, less the fleet's.

    Args:
        frame: Released rows: ``lot_id``, ``known_at_h``, ``entity_col``, ``column``.
        entity_col: Column naming the machine (``chamber_id``, ``tool_id``, ...).
        column: The value compared (any numeric column, in its own units).
        start_h: Window start (lot time), h.
        end_h: Window end (exclusive), h.
        since_h: The earlier level is lots in ``[since_h - baseline_h, since_h)``;
            defaults to ``start_h``.
        baseline_h: Length of the earlier level's window, h.
        min_n: Rows needed on each side.

    Returns:
        Indexed by entity: ``n`` (rows in the window), ``change`` (window mean minus
        earlier mean), ``fleet`` (median change of the other entities, 0 with fewer
        than 3 entities), ``statistic`` (change minus fleet) and ``z`` (statistic over
        its standard error). Entities short of ``min_n`` rows are left out.
    """
    since_h = start_h if since_h is None else since_h
    empty = pd.DataFrame(columns=["n", "change", "fleet", "statistic", "z"])
    if frame.empty or column not in frame:
        return empty
    rows = frame[frame[column].notna()]
    t = lot_time(rows)
    try:
        values = rows[column].astype(float)
    except (TypeError, ValueError):
        numeric = list(frame.select_dtypes("number").columns)
        raise ValueError(f"column {column!r} is not numeric: {numeric}") from None

    def stats(mask: pd.Series) -> pd.DataFrame:
        return (
            values[mask]
            .groupby(rows.loc[mask, entity_col])
            .agg(["count", "mean", "var"])
        )

    now = stats((t >= start_h) & (t < end_h))
    before = stats((t >= since_h - baseline_h) & (t < since_h))
    both = now.merge(before, left_index=True, right_index=True, suffixes=("", "_b"))
    both = both[(both["count"] >= min_n) & (both["count_b"] >= min_n)]
    if both.empty:
        return empty
    change = both["mean"] - both["mean_b"]
    fleet = pd.Series(0.0, index=both.index)
    if len(both) >= MIN_FLEET:
        fleet = pd.Series(
            [change.drop(e).median() for e in both.index], index=both.index
        )
    se = np.sqrt(both["var"] / both["count"] + both["var_b"] / both["count_b"])
    statistic = change - fleet
    z = statistic / se.where(se > 0)
    out = {"n": both["count"], "change": change, "fleet": fleet, "statistic": statistic}
    return pd.DataFrame(out | {"z": z})


def choose_wafers(
    seen_x: np.ndarray,
    seen_y: np.ndarray,
    new_x: np.ndarray,
    k: int,
    noise: float = 0.1,
) -> list[int]:
    """GP expected improvement (Jones et al. 1998): which candidates to measure.

    A Gaussian process with an RBF kernel (length = median pairwise distance) on
    standardized inputs predicts ``y`` for the candidates; the k with the highest
    expected improvement over the best ``y`` seen are chosen.

    Args:
        seen_x: Inputs of measured wafers, shape (n, d).
        seen_y: Their measured values (larger is more interesting), shape (n,).
        new_x: Inputs of candidate wafers, shape (m, d).
        k: How many to choose.
        noise: Observation noise variance, in units of the standardized ``y``.

    Returns:
        Indices into ``new_x``, best first (the first k if fewer than 2 are measured).
    """
    k = min(k, len(new_x))
    if len(seen_y) < 2 or k <= 0:
        return list(range(max(k, 0)))
    mu, sd = seen_x.mean(0), seen_x.std(0) + 1e-9
    a, b = (seen_x - mu) / sd, (new_x - mu) / sd
    y = (seen_y - seen_y.mean()) / (seen_y.std() + 1e-9)
    length_sq = float(np.median(cdist(a, a, "sqeuclidean"))) or 1.0
    gram = np.exp(-0.5 * cdist(a, a, "sqeuclidean") / length_sq)
    cross = np.exp(-0.5 * cdist(b, a, "sqeuclidean") / length_sq)
    chol = np.linalg.cholesky(gram + noise * np.eye(len(a)))
    mean = cross @ cho_solve((chol, True), y)
    v = solve_triangular(chol, cross.T, lower=True)
    sigma = np.sqrt(np.clip(1.0 - (v**2).sum(0), 1e-12, None))
    gain = mean - y.max()
    ei = gain * norm.cdf(gain / sigma) + sigma * norm.pdf(gain / sigma)
    return [int(i) for i in np.argsort(-ei, kind="stable")[:k]]


def pick_wafers(
    sensor: pd.DataFrame, depth: pd.DataFrame, new: pd.DataFrame, k: int
) -> list[str]:
    """Wafer IDs among ``new`` sensor rows to measure: GP-EI on |depth_resid| from
    the sensor values of the measured wafers (the most recent ``MAX_SEEN``)."""
    if sensor.empty or depth.empty or new.empty:
        return []
    cols = value_columns(sensor)
    seen = depth.merge(sensor[["wafer_uid", *cols]], on="wafer_uid").tail(MAX_SEEN)
    new = new[~new["wafer_uid"].isin(depth["wafer_uid"])]
    y = seen["depth_resid"].abs().to_numpy(float)
    picks = choose_wafers(seen[cols].to_numpy(float), y, new[cols].to_numpy(float), k)
    return new["wafer_uid"].iloc[picks].tolist()


def check_claim_baseline(
    frame: pd.DataFrame,
    entity_col: str,
    entity_id: str,
    column: str,
    since_h: float,
    now_h: float,
    checker_cfg: dict[str, Any],
    derived: list[Any] | None = None,
) -> None:
    """Raise ``ValueError`` if ``since_h`` leaves fewer than ``min_n`` baseline rows."""
    base_h = float(checker_cfg["baseline_h"])
    min_n = int(checker_cfg["min_n"])
    win_h = float(checker_cfg["window_h"])
    default_sug = max(now_h - win_h, 1.0)
    if since_h <= 0.0:
        raise ValueError(
            f"since_h {since_h} has 0 baseline rows on {entity_id} in "
            f"[{since_h - base_h:.0f}, {since_h:.0f}) h (must have {min_n}+; "
            f"pass onset hour, e.g. {default_sug:.0f})"
        )
    if frame.empty or not {"lot_id", "known_at_h"} <= set(frame.columns):
        return
    if derived is not None:
        vals = pd.to_numeric(pd.Series(derived, index=frame.index), errors="coerce")
    elif column in frame:
        vals = pd.to_numeric(frame[column], errors="coerce")
        if vals.isna().all() and frame[column].notna().any():
            return
    else:
        return
    keep = vals.notna() & np.isfinite(vals.to_numpy(float))
    if not keep.any():
        return
    rows = frame[keep]
    t = lot_time(rows)
    t_mine = np.sort(t[rows[entity_col].astype(str) == entity_id].to_numpy(float))
    count_b = int(((t_mine >= since_h - base_h) & (t_mine < since_h)).sum())
    if count_b >= min_n:
        return
    alt = now_h - win_h
    alt_b = int(((t_mine >= alt - base_h) & (t_mine < alt)).sum()) if alt > 0.0 else 0
    later = (
        float(math.ceil(float(t_mine[min_n - 1]) + 1e-6))
        if len(t_mine) >= min_n
        else math.inf
    )
    if later >= now_h and len(t_mine) >= min_n and float(t_mine[min_n - 1]) < now_h:
        later = 0.5 * (float(t_mine[min_n - 1]) + now_h)
    later_b = (
        int(((t_mine >= later - base_h) & (t_mine < later)).sum())
        if later < now_h
        else 0
    )
    if alt_b >= min_n or later_b >= min_n:
        sug = alt if alt_b >= min_n else later
        raise ValueError(
            f"since_h {since_h} has {count_b} baseline rows on {entity_id} in "
            f"[{since_h - base_h:.0f}, {since_h:.0f}) h (must have {min_n}+; "
            f"pass onset hour, e.g. {sug:.0f})"
        )
