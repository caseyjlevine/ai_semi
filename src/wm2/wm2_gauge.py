"""Cross-entity gauge bias attribution for metrology tools.

When a ``metrology_tool`` shifts ``depth_dev`` or ``cd_dev`` consistently across at
least two upstream chambers/scanners while other gauges (if any), inline sensor traces
and wafer sort fail rates do not corroborate a fleet-wide process shift, WM2 attributes
the shared offset to the gauge:

1. Upstream ``etch_depth`` / ``adi_cd`` readings from that gauge are de-biased before
   building chamber and scanner predictions, preventing false holds on innocent tools.
2. ``metrology_tool`` leads receive expected corrupted-reading / false-hold equivalents
   saved over the cohort horizon when inspected and repaired.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from wm2.tables import Released
from wm2.wm2_data import Refs, product_family

MAD_TO_SD = 1.4826
MIN_SD = 0.005
MIN_UPSTREAM = 2
MIN_READS = 4
BIAS_SIGMA = 2.0


def _robust_sd(values: np.ndarray) -> float:
    if len(values) < 4:
        return 0.015
    med = float(np.median(values))
    sd = MAD_TO_SD * float(np.median(np.abs(values - med)))
    return max(sd, MIN_SD)


def _sort_jumped(sort: pd.DataFrame, as_of_h: float, window_h: float) -> bool:
    """True if recent wafer sort shows a fleet-wide fail jump (> 15% above baseline)."""
    if len(sort) < 40:
        return False
    fail = 1.0 - sort["pass"].to_numpy(float)
    t = sort["known_at_h"].to_numpy(float)
    recent = fail[t > as_of_h - window_h]
    earlier = fail[t <= as_of_h - window_h]
    if len(recent) < 20 or len(earlier) < 20:
        return False
    return float(recent.mean() - earlier.mean()) > 0.15


def _sensors_corroborate(
    frame: pd.DataFrame,
    upstream_col: str,
    machines: list[str],
    as_of_h: float,
    window_h: float,
) -> bool:
    """True if >= half of ``machines`` shifted > 3 SD on inline traces."""
    cols = [c for c in frame.columns if str(c).endswith("_mean")]
    if frame.empty or not cols or len(machines) < MIN_UPSTREAM:
        return False
    t = frame["known_at_h"].to_numpy(float)
    rec_mask = (t > as_of_h - window_h) & (t <= as_of_h)
    base_mask = (t > as_of_h - 4.0 * window_h) & (t <= as_of_h - window_h)
    if rec_mask.sum() < 10 or base_mask.sum() < 10:
        return False
    shifted = 0
    for m in machines:
        on = frame[upstream_col].astype(str).to_numpy() == str(m)
        rec, base = frame.loc[on & rec_mask, cols], frame.loc[on & base_mask, cols]
        if len(rec) < 2 or len(base) < 3:
            continue
        sd = base.std(ddof=0).to_numpy(float) + 1e-6
        z = np.abs(rec.mean().to_numpy(float) - base.mean().to_numpy(float)) / sd
        if float(np.nanmax(z)) > 3.0:
            shifted += 1
    return shifted >= max(MIN_UPSTREAM, (len(machines) + 1) // 2)


def _kind_biases(
    reads: pd.DataFrame,
    upstream_df: pd.DataFrame,
    upstream_col: str,
    ref_map: dict[str, float],
    as_of_h: float,
    window_h: float,
    sort_jumped: bool,
) -> dict[str, dict[str, Any]]:
    if reads.empty or upstream_df.empty or not ref_map:
        return {}
    cols = ["wafer_uid", upstream_col] + (
        ["product"] if "product" in upstream_df.columns else []
    )
    joined = reads.merge(upstream_df[cols].drop_duplicates("wafer_uid"), on="wafer_uid")
    if joined.empty or "product" not in joined.columns:
        return {}
    default_ref = float(np.median(list(ref_map.values())))
    ref = joined["product"].map(product_family).map(ref_map).fillna(default_ref)
    dev = joined["mean_um"].to_numpy(float) / ref.to_numpy(float) - 1.0
    joined = joined.assign(dev=dev)
    sigma = _robust_sd(dev)
    out: dict[str, dict[str, Any]] = {}
    for gauge, g_all in joined.groupby("metrology_tool_id"):
        gauge = str(gauge)
        span = window_h
        recent = g_all[g_all["measured_h"] > as_of_h - span]
        if len(recent) < MIN_READS:
            span = 2.0 * window_h
            recent = g_all[g_all["measured_h"] > as_of_h - span]
        by_up = recent.groupby(upstream_col)["dev"].agg(["mean", "count"])
        if len(recent) < MIN_READS or len(by_up) < MIN_UPSTREAM:
            continue
        means = by_up["mean"].to_numpy(float)
        med = float(np.median(means))
        sign = 1.0 if med >= 0.0 else -1.0
        consistent = int((sign * means > BIAS_SIGMA * sigma).sum())
        if consistent < max(MIN_UPSTREAM, (len(means) + 1) // 2):
            continue
        others = joined[
            (joined["metrology_tool_id"].astype(str) != gauge)
            & (joined["measured_h"] > as_of_h - span)
        ]
        bias = med
        if not others.empty:
            other_up = others.groupby(upstream_col)["dev"].mean()
            shared = by_up.index.intersection(other_up.index)
            if len(shared) >= 1:
                diff = (by_up.loc[shared, "mean"] - other_up.loc[shared]).to_numpy(
                    float
                )
                other_med = float(np.median(other_up.loc[shared].to_numpy(float)))
                if (
                    abs(float(np.median(diff))) <= BIAS_SIGMA * sigma
                    or abs(med) <= abs(other_med) + 1.5 * sigma
                ):
                    continue
                bias = float(np.median(diff))
        machines = [str(u) for u in by_up.index]
        if sort_jumped or _sensors_corroborate(
            upstream_df, upstream_col, machines, as_of_h, span
        ):
            continue
        hist = g_all[g_all["measured_h"] >= max(0.0, as_of_h - 240.0)].sort_values(
            "measured_h"
        )
        flagged = hist[sign * hist["dev"].to_numpy(float) > 1.5 * sigma]
        onset_h = (
            float(flagged["measured_h"].iloc[0]) if len(flagged) else as_of_h - span
        )
        rate_rph = len(recent) / max(min(span, max(as_of_h, 1.0)), 1.0)
        out[gauge] = {
            "bias_dev": float(bias),
            "sigma_dev": float(sigma),
            "rate_rph": float(rate_rph),
            "n_upstream": int(len(by_up)),
            "onset_h": onset_h,
        }
    return out


def estimate_gauge_bias(
    data: Released, refs: Refs, as_of_h: float, window_h: float = 48.0
) -> dict[str, dict[str, Any]]:
    """Estimated gauge bias per ``metrology_tool_id`` from data known by ``as_of_h``.

    Returns:
        ``gauge_id -> {"kind", "bias_dev", "sigma_dev", "rate_rph", "n_upstream",
        "onset_h"}`` for each gauge exhibiting an uncorroborated multi-tool offset.
    """
    cut = data.cut(as_of_h=as_of_h)
    met = cut.table("metrology")
    if met.empty:
        return {}
    jumped = _sort_jumped(cut.table("sort"), as_of_h, window_h)
    found: dict[str, dict[str, Any]] = {}
    depth_b = _kind_biases(
        met[met["kind"] == "etch_depth"],
        cut.table("sensor"),
        "chamber_id",
        refs.product_depth_um,
        as_of_h,
        window_h,
        jumped,
    )
    for g, info in depth_b.items():
        found[g] = {"kind": "etch_depth", **info}
    litho = cut.table("litho")
    if refs.has_litho and not litho.empty:
        if "product" not in litho.columns and len(cut.table("lot_history")):
            lh = cut.table("lot_history")
            prod = lh[lh["step"] == "start"].set_index("lot_id")["product"]
            litho = litho.assign(product=litho["lot_id"].map(prod))
        cd_b = _kind_biases(
            met[met["kind"] == "adi_cd"],
            litho,
            "scanner_id",
            refs.product_cd_um,
            as_of_h,
            window_h,
            jumped,
        )
        for g, info in cd_b.items():
            if g not in found or abs(info["bias_dev"]) > abs(found[g]["bias_dev"]):
                found[g] = {"kind": "adi_cd", **info}
    return found


def debias_metrology(data: Released, biases: dict[str, dict[str, Any]]) -> Released:
    """Return ``data`` with detected gauge offsets removed from affected readings."""
    if not biases or "metrology" not in data.tables or data.tables["metrology"].empty:
        return data
    met = data.tables["metrology"].copy()
    mean_um = met["mean_um"].to_numpy(float).copy()
    tool = met["metrology_tool_id"].astype(str).to_numpy()
    kind = met["kind"].astype(str).to_numpy()
    measured = met["measured_h"].to_numpy(float)
    for gauge, info in biases.items():
        b = float(info["bias_dev"])
        if abs(b) <= 1e-9 or 1.0 + b <= 0.1:
            continue
        mask = (tool == gauge) & (kind == info["kind"]) & (measured >= info["onset_h"])
        mean_um[mask] = mean_um[mask] / (1.0 + b)
    met["mean_um"] = mean_um
    return Released(dict(data.tables, metrology=met), data.since_h, data.as_of_h)


def gauge_wafers_lost(
    biases: dict[str, dict[str, Any]],
    gauge_id: str,
    action_kind: str,
    hours: float,
    horizon_h: float,
    repair_h: float,
    spec_thr: float | None = None,
) -> float:
    """Expected corrupted-reading / false-hold wafer-equivalents for ``gauge_id``."""
    info = biases.get(str(gauge_id))
    if info is None:
        return 0.0
    b, sigma = abs(info["bias_dev"]), info["sigma_dev"]
    thr = spec_thr if spec_thr and spec_thr > 2.0 * sigma else 4.5 * sigma
    p_fault = float(
        np.clip((b - 2.0 * sigma) / max(thr - 2.0 * sigma, sigma), 0.0, 1.0)
    )
    span = (
        min(hours + repair_h, horizon_h)
        if action_kind == "inspect_repair"
        else horizon_h
    )
    return float(p_fault * info["rate_rph"] * max(span, 0.0))
