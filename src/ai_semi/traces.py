"""Unsealed trace store helpers, clean-cycle removal and Colab delta sync.

Method-side module (never imports ``ai_semi.fab`` or sealed modules). Provides:
- ``clean_trace_stats``: log-stabilized (``_std``/``_range``) and causal daily wet-clean
  cycle removal across all 40 ``trace_stats`` columns, matching ``depth_resid``;
- ``trace_chain``: resolves ``<arm>/traces`` folders across ``continue_from`` blocks;
- ``can_cut_fit`` / ``value_slice`` / ``expand_values``: pre-lookback model fit cutoff
  and 504 h ``value`` windowing grouped by lot;
- ``gpu_trace_sync`` / ``send_gpu_fit``: incremental sha256-verified Colab trace sync.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai_semi import config
from ai_semi.methods.helpers import lot_time

TRACE_BYTES = 100 * 5 * 4
TRACE_INDEX_COLS = (
    "wafer_uid", "lot_id", "product", "slot",
    "tool_id", "chamber_id", "end_h", "known_at_h",
)  # fmt: skip
MIN_FIT_WAFERS = 75
QUAD_WAFERS_HUNDREDS = 1.5
MIN_PRE_LOOKBACK_ROWS = 200
MIN_PRE_LOOKBACK_MET = 40
SENT_TRACES: dict[tuple[str, str], tuple[int, str]] = {}


def trace_index(tables: Any) -> pd.DataFrame:
    """Index view (``tables['trace']``) of traced wafers known up to ``as_of_h``."""
    raw = tables.table("trace_stats")
    if raw.empty:
        return pd.DataFrame(columns=list(TRACE_INDEX_COLS))
    return raw.loc[:, list(TRACE_INDEX_COLS)].copy()


def _clean_wsc(raw: pd.DataFrame, maint: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized ``(wafers_since_clean / 100, cycle_id)`` per wafer in ``raw``."""
    n = len(raw)
    wsc, cycle = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.int64)
    cleans = maint[maint["kind"] == "wet_clean"] if len(maint) else maint
    chambers, end_h = raw["chamber_id"].to_numpy(), raw["end_h"].to_numpy(np.float64)
    for ch in pd.unique(chambers):
        idx = np.flatnonzero(chambers == ch)
        ends = (
            np.sort(cleans.loc[cleans["chamber_id"] == ch, "end_h"].to_numpy(float))
            if len(cleans)
            else np.empty(0, dtype=np.float64)
        )
        cyc = (
            np.searchsorted(ends, end_h[idx], side="right")
            if len(ends)
            else np.zeros(len(idx), dtype=np.int64)
        )
        cycle[idx] = cyc
        _, first_pos = np.unique(cyc, return_index=True)
        starts = np.zeros(len(idx), dtype=np.int64)
        for fp in first_pos:
            starts[cyc == cyc[fp]] = fp
        wsc[idx] = (np.arange(len(idx)) - starts) / 100.0
    return wsc, cycle


def clean_trace_stats(tables: Any) -> pd.DataFrame:
    """``trace_stats`` with log-stabilized scales and clean drift removed causally."""
    raw = tables.table("trace_stats")
    if raw.empty:
        return raw
    maint = tables.table("maintenance")
    fit_until = math.floor(tables.now_h() / 24.0) * 24.0
    key = (len(raw), len(maint), fit_until)
    cached = getattr(tables, "_trace_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    wsc, cycle = _clean_wsc(raw, maint)
    vcols = [c for c in raw.columns if c not in TRACE_INDEX_COLS]
    vals = raw[vcols].to_numpy(np.float64, copy=True)
    scale_idx = [i for i, c in enumerate(vcols) if c.endswith(("_std", "_range"))]
    vals[:, scale_idx] = np.log(np.maximum(vals[:, scale_idx], 1e-6))
    chambers = raw["chamber_id"].to_numpy()
    products = raw["product"].astype(str).to_numpy()
    past_mask = raw["known_at_h"].to_numpy(np.float64) <= fit_until
    for ch in pd.unique(chambers):
        mp = past_mask & (chambers == ch)
        if int(mp.sum()) < MIN_FIT_WAFERS:
            continue
        xp, yp = wsc[mp], vals[mp]
        lo, hi = float(xp.min()), float(xp.max())
        if hi - lo < 0.6:
            continue
        quad = (hi - lo) >= QUAD_WAFERS_HUNDREDS
        design = np.column_stack([xp * xp, xp]) if quad else xp[:, None]
        codes = pd.factorize(pd.MultiIndex.from_arrays([cycle[mp], products[mp]]))[0]
        multi = np.bincount(codes)[codes] >= 2
        if int(multi.sum()) < MIN_FIT_WAFERS:
            continue
        cm = pd.factorize(codes[multi])[0]
        kg = int(cm.max()) + 1
        cnt = np.bincount(cm, minlength=kg)[:, None].astype(np.float64)
        xd, yd = design[multi].copy(), yp[multi].copy()
        for j in range(xd.shape[1]):
            xd[:, j] -= (np.bincount(cm, xd[:, j], kg) / cnt[:, 0])[cm]
        for j in range(yd.shape[1]):
            yd[:, j] -= (np.bincount(cm, yd[:, j], kg) / cnt[:, 0])[cm]
        coef, *_ = np.linalg.lstsq(xd, yd, rcond=None)
        ma = chambers == ch
        xm = np.maximum(wsc[ma], lo)
        xc, over = np.minimum(xm, hi), np.clip(xm - hi, 0.0, 1.0)
        pred = (
            (xc[:, None] ** 2) * coef[0:1]
            + xc[:, None] * coef[1:2]
            + over[:, None] * (2.0 * hi * coef[0:1] + coef[1:2])
            if quad
            else (xc + over)[:, None] * coef
        )
        vals[ma] -= pred
    out = raw.copy()
    out[vcols] = vals
    tables._trace_cache = (key, out)
    return out


def trace_chain(arm_folder: Path | None) -> list[Path]:
    """Ordered ``<arm>/traces`` directories across ``continued_from`` (oldest first)."""
    if arm_folder is None:
        return []
    cur, arms = Path(arm_folder), [Path(arm_folder)]
    while (cur.parent / "provenance.json").exists():
        prov = json.loads((cur.parent / "provenance.json").read_text())
        earlier = prov.get("continued_from") or (
            prov.get("config", {}).get("run", {}).get("job", {}).get("continue_from")
            if "continued_from" not in prov
            else None
        )
        if not earlier:
            break
        root = cur.parents[2] if len(cur.parents) >= 3 else None
        try:
            cur = config.find(f"runs/{earlier}", root) / cur.name
        except FileNotFoundError:
            break
        arms.append(cur)
    ordered = arms[::-1]
    return [
        *(p / "traces" for p in ordered[:-1] if (p / "traces").is_dir()),
        ordered[-1] / "traces",
    ]


def can_cut_fit(tables: Any, view: str, cutoff_h: float) -> bool:
    """Whether ``cutoff_h`` leaves enough pre-lookback rows to fit out-of-sample."""
    if cutoff_h <= 0.0:
        return False
    cut = tables.cut(cutoff_h)
    if len(cut.view(view)) < MIN_PRE_LOOKBACK_ROWS:
        return False
    if view in ("sensor", "trace_stats", "trace"):
        return len(cut.table("metrology")) >= MIN_PRE_LOOKBACK_MET
    return True


def value_slice(
    frame: pd.DataFrame, since_h: float, checker_cfg: dict[str, Any]
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Slice ``frame`` to lots from ``since_h - (lookback_h + baseline_h)`` onward."""
    min_h = since_h - (
        float(checker_cfg["lookback_h"]) + float(checker_cfg["baseline_h"])
    )
    if frame.empty or min_h <= 0.0 or "known_at_h" not in frame:
        return frame, None
    t = (
        lot_time(frame).to_numpy(float)
        if "lot_id" in frame
        else frame["known_at_h"].to_numpy(float)
    )
    mask = t >= min_h
    return (frame, None) if mask.all() else (frame.loc[mask], mask)


def expand_values(
    frame: pd.DataFrame, mask: np.ndarray | None, values: list[Any] | None
) -> list[Any] | None:
    """Map sliced ``value`` outputs back to ``frame`` length (``nan`` before slice)."""
    if values is None or mask is None or len(values) != int(mask.sum()):
        return values
    out: list[Any] = [math.nan] * len(frame)
    for idx, val in zip(np.flatnonzero(mask), values, strict=True):
        out[int(idx)] = math.nan if val is None else val
    return out


def _prefix_rows(folder: Path, cutoff_h: float) -> tuple[int, list[str]]:
    idx_file, f32_file = folder / "index.jsonl", folder / "traces.f32"
    if not (idx_file.is_file() and f32_file.is_file()):
        return 0, []
    max_rows = f32_file.stat().st_size // TRACE_BYTES
    kept: list[str] = []
    for raw in idx_file.read_bytes().split(b"\n")[:-1][:max_rows]:
        text = raw.decode()
        if float(json.loads(text)["known_at_h"]) <= cutoff_h:
            kept.append(text + "\n")
        else:
            break
    return len(kept), kept


def gpu_trace_sync(
    runtime_key: str, trace_dirs: list[Path], cutoff_h: float, force_full: bool = False
) -> tuple[dict[str, Any] | None, list[tuple[str, int, str]]]:
    """Build incremental trace payload for Colab ``/fit`` up to ``cutoff_h``."""
    segments, pending = [], []
    for folder in trace_dirs:
        n_rows, lines = _prefix_rows(Path(folder), cutoff_h)
        if n_rows == 0:
            continue
        tag = hashlib.sha256(str(Path(folder).resolve()).encode()).hexdigest()[:16]
        with (Path(folder) / "traces.f32").open("rb") as handle:
            raw_prefix = handle.read(n_rows * TRACE_BYTES)
        sha = hashlib.sha256(raw_prefix).hexdigest()
        prev = 0 if force_full else SENT_TRACES.get((runtime_key, tag), (0, ""))[0]
        from_row = min(prev, n_rows)
        delta_b = raw_prefix[from_row * TRACE_BYTES :] if from_row < n_rows else b""
        b64 = base64.b64encode(delta_b).decode() if delta_b else ""
        idx_s = "".join(lines[from_row:n_rows]) if from_row < n_rows else ""
        segments.append({
            "tag": tag, "from_row": from_row, "to_row": n_rows,
            "sha256": sha, "index": idx_s, "f32_b64": b64,
        })  # fmt: skip
        pending.append((tag, n_rows, sha))
    return (
        ({"cutoff_h": cutoff_h, "segments": segments}, pending)
        if segments
        else (None, [])
    )


def mark_gpu_traces_sent(runtime_key: str, pending: list[tuple[str, int, str]]) -> None:
    """Record confirmed trace prefixes cached on ``runtime_key``."""
    for tag, n_rows, sha in pending:
        if n_rows >= SENT_TRACES.get((runtime_key, tag), (0, ""))[0]:
            SENT_TRACES[(runtime_key, tag)] = (n_rows, sha)


def reset_gpu_traces(runtime_key: str) -> None:
    """Drop cached row counts for ``runtime_key`` so the next fit resends from 0."""
    for k in [k for k in SENT_TRACES if k[0] == runtime_key]:
        del SENT_TRACES[k]


def send_gpu_fit(
    rkey: str,
    job: dict[str, Any],
    trace_dirs: list[Path],
    cutoff_h: float | None,
    post_fn: Any,
) -> dict[str, Any]:
    """Attach incremental traces up to ``cutoff_h`` to ``job`` and resync on restart."""
    cut = math.inf if cutoff_h is None else float(cutoff_h)
    traces, pending = gpu_trace_sync(rkey, list(trace_dirs), cut)
    if traces is not None:
        job = job | {"traces": traces}
    got = post_fn(job)
    if got.get("trace_resync") and traces is not None:
        reset_gpu_traces(rkey)
        traces, pending = gpu_trace_sync(rkey, list(trace_dirs), cut, force_full=True)
        got = post_fn(job | {"traces": traces})
    if not got.get("error") and pending:
        mark_gpu_traces_sent(rkey, pending)
    return got
