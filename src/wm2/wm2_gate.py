"""WM2 gate harness: the chamber-only baselines as predictors, and lot-yield baselines.

The gate compares WM2 with WM0 and WM1 on held-out pool episodes, on two tests:

- **Intervention check** (the scorer's intervention ``evaluate``): predicted against
  true wafers saved by each action, and decision regret. :func:`chamber_predictor`
  turns a WM0 or WM1 tracker (passed in; WM2 imports no WM1 code) into a predictor. A
  chamber-only model cannot represent a deposition tool or spill-over to other
  chambers, so for a deposition tool it predicts no effect.
- **Lot yield**: at a decision time, predict the sort fail fraction of every lot
  already etched whose sort is not yet known. :func:`prior_lot_predictor` (product
  family x supplier mean from training) and :func:`chamber_recent_lot_predictor` (the
  chamber's recently sorted lots) are the simplest baselines.

**Model-free baselines WM2 must also beat.** They see the line, so WM2
does not win by construction against chamber-only models:

- :func:`flow_predictor`: wafers moved by an action x each destination chamber's recent
  loss rate. Routing shares come from the released lot history.
- :func:`fit_logistic_lot_model`: a logistic regression of lot fail fraction on the
  recent fail rates of the lot's etch chamber and deposition tool, plus the prior.

WM0 and WM1 are also refit in memory on WM2's training
seeds (:func:`refit_chamber_models`); the ship decision uses that same-data comparison.

This module never imports the scoring package (which reaches the fault package): actions
arrive duck-typed, with ``kind`` and ``hours`` attributes.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from wm2 import wm2_repair
from wm2.tables import Released
from wm2.wm2_data import LineSnapshot, product_family

# WM0/WM1 hourly action codes (world/data.py ACTIONS: run, hold, wet_clean).
_RUN, _HOLD, _CLEAN = 0, 1, 2
RATE_WINDOW_H = 48
RECENT_WINDOW_H = 168.0
# Below this many sorted wafers a recent rate is not used (fleet rate instead).
MIN_RATE_WAFERS = 50
# Action kinds of the intervention check (scoring.intervention.ACTION_KINDS).
FLOW_KINDS = ("none", "hold", "reroute", "wet_clean", "inspect_repair")


# ------------------------------------------------------- intervention predictors
def make_tracker(
    fitted: dict[str, Any],
    kind: str,
    decisions: dict[str, Any],
    tracker: Callable[..., Any],
    decision_config: Callable[..., Any],
) -> Any:
    """A WM0 or WM1 tracker from fitted chamber models (shipped or refit).

    Args:
        fitted: Fitted chamber models (``wm0_params``, ``loss_curve``, ``wm1``).
        kind: ``wm0`` or ``wm1``.
        decisions: The decision settings.
        tracker: The WM1 code's tracker class (``WorldTracker``), passed in.
        decision_config: Its decision-settings class (``DecisionConfig``).

    Raises:
        ValueError: If ``kind`` is ``wm1`` and no WM1 was fitted.
    """
    if kind == "wm1" and fitted.get("wm1") is None:
        raise ValueError("WM1 requested but the fitted models have no WM1")
    return tracker(
        kind,
        fitted["wm0_params"],
        fitted["loss_curve"],
        fitted.get("wm1"),
        decision_config(**decisions),
    )


def refit_chamber_models(
    train: list[Released], wm_cfg: dict[str, Any], fit_models: Callable[..., dict]
) -> dict:
    """WM0, the loss curve and WM1 fitted in memory on ``train`` (nothing saved), by
    the WM1 code's ``fit_models``, passed in."""
    return fit_models(train, wm_cfg, train_wm1=True)


def chamber_plan(
    kind: str,
    hours: float,
    horizon_h: float,
    clean_h: float,
    rate_wph: float,
    *,
    repair_h: float = 0.0,
    repaired: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Hourly action codes and wafers etched for one action on one chamber.

    Args:
        kind: ``none``, ``hold``, ``reroute``, ``wet_clean`` or ``inspect_repair``.
        hours: Hold, reroute or inspection length, hours.
        horizon_h: Plan length, hours.
        clean_h: Wet-clean duration, hours.
        rate_wph: The chamber's recent throughput, wafers per hour.
        repair_h: Repair duration after a positive inspection, hours.
        repaired: For ``inspect_repair``, whether the inspection finds a fault.

    Returns:
        ``(actions, wafers)`` per hour. A chamber-only model sees a reroute as a hold:
        the chamber etches nothing, and where the work goes is outside its view. A
        repair is down time that returns the chamber reset, which in WM0/WM1's action
        codes is a clean lasting ``repair_h``.

    Raises:
        ValueError: On an unknown action kind, or a repair without ``repair_h``.
    """
    n = int(math.ceil(horizon_h))
    actions = np.full(n, _RUN, dtype=int)
    if kind in ("hold", "reroute", "inspect_repair"):
        actions[: int(math.ceil(hours))] = _HOLD
    elif kind == "wet_clean":
        actions[: int(math.ceil(clean_h))] = _CLEAN
    elif kind != "none":
        raise ValueError(f"unknown action kind {kind!r}")
    if kind == "inspect_repair" and repaired:
        if not repair_h > 0:
            raise ValueError(f"a repair needs repair_h > 0, got {repair_h}")
        start = int(math.ceil(hours))
        actions[start : start + int(math.ceil(repair_h))] = _CLEAN
    wafers = np.where(actions == _RUN, rate_wph, 0.0)
    return actions, wafers


def chamber_predictor(tracker: Any, horizon_h: float, clean_h: float, repair_h: float):
    """An intervention predictor (``scoring.intervention.Predictor``) from a tracker.

    The tracker is refreshed once per released view (the caller passes the same view
    for every action at a decision point). Predicted wafers lost are the tracker's
    expected loss on that chamber over ``horizon_h``.

    Inspect-and-repair: the engineer repairs only a chamber found faulty. A
    chamber-only model cannot tell a planted fault from ordinary drift, so its
    probability of a repair is its own belief that the chamber is out of spec by the
    end of the inspection (``prognosis``: excess fail probability above
    ``loss_start_prob``), and :func:`~wm2.wm2_repair.mix_repair` mixes the
    repaired and unrepaired plans, as for WM2.
    """
    seen: dict[str, Any] = {"data": None}

    def predict(data: Released, as_of_h: float, entity: str, entity_type: str, spec):
        if entity_type != "etch":
            return {"wafers_lost": 0.0}
        if seen["data"] is not data:
            tracker.refresh(data)
            seen["data"] = data
        hours = tracker.hours
        mine = hours[hours["chamber_id"] == entity] if len(hours) else hours
        if mine.empty or entity not in tracker.trackers:
            return {"wafers_lost": 0.0}
        rate = float(mine.sort_values("hour")["wafers"].tail(RATE_WINDOW_H).mean())

        def lost(repaired: bool) -> float:
            actions, wafers = chamber_plan(
                spec.kind, spec.hours, horizon_h, clean_h, rate,
                repair_h=repair_h, repaired=repaired,
            )  # fmt: skip
            return tracker.expected_lost(entity, actions, wafers)

        if spec.kind != wm2_repair.REPAIR_KIND:
            return {"wafers_lost": lost(False)}
        p = tracker.prognosis(entity, max(float(spec.hours), 1.0))["p_within"]
        repaired = lost(True)  # this call order keeps WM0's sampling stream as before
        return {"wafers_lost": wm2_repair.mix_repair(p, repaired, lost(False))}

    return predict


def line_rates(data: Released, window_h: float = RECENT_WINDOW_H) -> dict[str, Any]:
    """Recent throughput, routing shares and sort loss rates from released data.

    Args:
        data: Released view at the decision time.
        window_h: Look-back window, hours (lots etched, or wafers sorted, within it).

    Returns:
        ``chamber_wph`` and ``dep_wph`` (wafers per hour), ``flows`` (lots, dep tool
        x chamber), ``share`` (the same as routing fractions, rows sum to 1),
        ``chamber_loss`` and ``dep_loss`` (recent sort fail fraction; the fleet rate
        where too few wafers were sorted) and ``fleet_loss``.
    """
    history, sort = data.table("lot_history"), data.table("sort")
    now = data.as_of_h if np.isfinite(data.as_of_h) else history["known_at_h"].max()
    since = now - window_h
    dep = history[history["step"] == "dep"].set_index("lot_id")["tool_id"]
    etch_rows = history[history["step"] == "etch"]
    etch = etch_rows.set_index("lot_id")["chamber_id"]
    recent = etch_rows[etch_rows["move_out_h"] > since]
    lot_size = 25.0 if sort.empty else float(sort.groupby("lot_id").size().max())
    chamber_wph = recent.groupby("chamber_id").size() * lot_size / window_h
    flows = pd.crosstab(recent["lot_id"].map(dep), recent["chamber_id"])
    share = flows.div(flows.sum(axis=1), axis=0)
    dep_rows = history[(history["step"] == "dep") & (history["move_out_h"] > since)]
    dep_wph = dep_rows.groupby("tool_id").size() * lot_size / window_h
    sorted_ = sort[sort["known_at_h"] > since] if len(sort) else sort
    fail = (1.0 - sorted_["pass"].astype(float)) if len(sorted_) else pd.Series()
    fleet = float(fail.mean()) if len(fail) else 0.0

    def rate(by: pd.Series) -> pd.Series:
        frame = pd.DataFrame({"key": sorted_["lot_id"].map(by), "fail": fail})
        stats = frame.groupby("key")["fail"].agg(["mean", "size"])
        return stats["mean"].where(stats["size"] >= MIN_RATE_WAFERS, fleet)

    out = {
        "chamber_wph": chamber_wph,
        "dep_wph": dep_wph,
        "flows": flows,
        "share": share,
        "chamber_loss": rate(etch) if len(sorted_) else pd.Series(dtype=float),
        "dep_loss": rate(dep) if len(sorted_) else pd.Series(dtype=float),
        "fleet_loss": fleet,
    }
    litho_df = data.table("litho")
    if not litho_df.empty:
        litho_rows = history[
            (history["step"] == "litho") & (history["move_out_h"] > since)
        ]
        litho_by_lot = history[history["step"] == "litho"].set_index("lot_id")[
            "chamber_id"
        ]
        out["scanner_wph"] = (
            litho_rows.groupby("chamber_id").size() * lot_size / window_h
        )
        out["scanner_loss"] = (
            rate(litho_by_lot) if len(sorted_) else pd.Series(dtype=float)
        )
    return out


def flow_saved(
    rates: dict[str, Any],
    entity: str,
    entity_type: str,
    kind: str,
    hours: float,
    horizon_h: float,
    clean_h: float,
    repair_h: float,
) -> float:
    """Wafers an action saves by the flow heuristic (positive = fewer lost).

    - hold: the entity's lots wait and then run where they would have: 0.
    - reroute: wafers moved = the entity's throughput x hours; saved = moved x (its
      route's loss rate minus the loss rate of where they go instead).
    - wet clean (PM) or inspect-and-repair: the entity's excess loss over the fleet
      stops for the rest of the horizon after the downtime. Excess loss over the
      fleet stands in for the chance that an inspection finds a fault.

    Raises:
        ValueError: On an unknown action kind or entity type.
    """
    fleet = rates["fleet_loss"]
    share = rates["share"]
    c_loss = rates["chamber_loss"]

    def loss_of(chamber: str) -> float:
        return float(c_loss.get(chamber, fleet))

    def route_loss(dep: str, exclude: str | None = None) -> float:
        if dep not in share.index:
            return fleet
        row = share.loc[dep].drop(labels=[exclude] if exclude in share else [])
        if row.sum() <= 0:
            return fleet
        row = row / row.sum()
        return float(sum(w * loss_of(c) for c, w in row.items()))

    if kind not in FLOW_KINDS:
        raise ValueError(f"unknown action kind {kind!r}; expected one of {FLOW_KINDS}")
    if entity_type not in ("etch", "dep", "litho"):
        raise ValueError(f"entity type must be etch, dep or litho, got {entity_type!r}")
    if kind in ("none", "hold"):
        return 0.0
    if entity_type == "litho":
        if "scanner_wph" not in rates:
            return 0.0
        rate = float(rates["scanner_wph"].get(entity, 0.0))
        s_loss = rates["scanner_loss"]
        own = float(s_loss.get(entity, fleet))
        if kind == "reroute":
            others = rates["scanner_wph"].drop(labels=[entity], errors="ignore")
            if others.sum() <= 0:
                return 0.0
            elsewhere = sum(
                w / others.sum() * float(s_loss.get(s, fleet))
                for s, w in others.items()
            )
            return rate * hours * (own - elsewhere)
        down = clean_h if kind == "wet_clean" else hours + repair_h
        return rate * max(horizon_h - down, 0.0) * max(own - fleet, 0.0)
    if entity_type == "etch":
        rate = float(rates["chamber_wph"].get(entity, 0.0))
        own = loss_of(entity)
        if kind == "reroute":
            flows = rates["flows"]
            inflow = flows[entity] if entity in flows else pd.Series(dtype=float)
            weights = inflow / inflow.sum() if inflow.sum() > 0 else inflow
            elsewhere = sum(
                w * route_loss(d, exclude=entity) for d, w in weights.items()
            )
            elsewhere = elsewhere if len(weights) else fleet
            return rate * hours * (own - elsewhere)
        down = clean_h if kind == "wet_clean" else hours + repair_h
        return rate * max(horizon_h - down, 0.0) * max(own - fleet, 0.0)
    rate = float(rates["dep_wph"].get(entity, 0.0))
    if kind == "reroute":
        others = rates["dep_wph"].drop(labels=[entity], errors="ignore")
        if others.sum() <= 0:
            return 0.0
        elsewhere = sum(w / others.sum() * route_loss(d) for d, w in others.items())
        return rate * hours * (route_loss(entity) - elsewhere)
    own = float(rates["dep_loss"].get(entity, fleet))
    down = clean_h if kind == "wet_clean" else hours + repair_h
    return rate * max(horizon_h - down, 0.0) * max(own - fleet, 0.0)


def flow_predictor(
    horizon_h: float, clean_h: float, repair_h: float, window_h: float = RECENT_WINDOW_H
):
    """Intervention predictor from :func:`flow_saved` (a model-free baseline).

    Wafers lost are reported relative to doing nothing (``-saved``); only
    differences between actions are scored.
    """
    seen: dict[str, Any] = {"data": None, "rates": None}

    def predict(data: Released, as_of_h: float, entity: str, entity_type: str, spec):
        if seen["data"] is not data:
            seen["rates"] = line_rates(data, window_h)
            seen["data"] = data
        saved = flow_saved(
            seen["rates"], entity, entity_type, spec.kind, spec.hours, horizon_h,
            clean_h, repair_h,
        )  # fmt: skip
        return {"wafers_lost": -saved}

    return predict


# ------------------------------------------------------------ lot-yield gate
LotPredictor = Callable[[Released, LineSnapshot, pd.DataFrame], np.ndarray]
"""``(released view, snapshot, pending lots)`` -> predicted sort fail fraction per
pending lot."""


def pending_lots(snap: LineSnapshot, full_lots: pd.DataFrame) -> pd.DataFrame:
    """Lots etched by the snapshot time whose sort is unknown then but known later.

    Args:
        snap: Snapshot at the decision time.
        full_lots: The full episode's lot table (truth for scoring only).

    Returns:
        The snapshot's rows for those lots, with ``true_fail`` from ``full_lots``.
    """
    lots = snap.lots
    etched = lots["etch_node"] >= 0
    unknown = lots["fail"].isna()
    truth = full_lots.set_index("lot_id")
    later = lots["lot_id"].map(truth["fail_known_h"]).lt(math.inf)
    out = lots[etched & unknown & later].copy()
    out["true_fail"] = out["lot_id"].map(truth["fail"]).to_numpy(float)
    return out.reset_index(drop=True)


def fit_lot_prior(train_lots: list[pd.DataFrame]) -> dict[str, Any]:
    """Mean lot fail fraction by product family x supplier, and overall, from training.

    Raises:
        ValueError: If no training lot has a sort result.
    """
    lots = pd.concat(train_lots, ignore_index=True)
    lots = lots[lots["fail"].notna()]
    if lots.empty:
        raise ValueError("no sorted lots in the training episodes")
    key = lots["product"].map(product_family) + "|" + lots["supplier"]
    return {
        "by_group": {
            str(k): float(v) for k, v in lots.groupby(key)["fail"].mean().items()
        },
        "overall": float(lots["fail"].mean()),
    }


def prior_lot_predictor(prior: dict[str, Any]) -> LotPredictor:
    """Training mean by product family x supplier (overall mean if unseen)."""

    def predict(data, snap, pending):
        key = pending["product"].map(product_family) + "|" + pending["supplier"]
        return key.map(prior["by_group"]).fillna(prior["overall"]).to_numpy(float)

    return predict


def chamber_recent_lot_predictor(
    prior: dict[str, Any], window_h: float = RECENT_WINDOW_H
) -> LotPredictor:
    """The etch chamber's mean fail fraction over lots sorted in the last window.

    Persistence: whatever the chamber's last known yield was, it stays. Falls back to
    the prior where the chamber has no lot sorted in the window.
    """
    fallback = prior_lot_predictor(prior)

    def predict(data, snap, pending):
        lots = snap.lots
        recent = lots[lots["fail"].notna() & (lots["sort_h"] > snap.as_of_h - window_h)]
        by_chamber = recent.groupby("etch_node")["fail"].mean()
        guess = pending["etch_node"].map(by_chamber).to_numpy(float)
        base = fallback(data, snap, pending)
        return np.where(np.isfinite(guess), guess, base)

    return predict


LOGISTIC_FEATURES = ("chamber_rate", "dep_rate", "prior", "chamber_known", "dep_known")


def lot_features(
    snap: LineSnapshot,
    pending: pd.DataFrame,
    prior: dict[str, Any],
    window_h: float = RECENT_WINDOW_H,
) -> pd.DataFrame:
    """Features of pending lots from what is known at the snapshot.

    The recent fail rate of the lot's etch chamber and of its deposition tool (lots
    sorted in the window; the prior where none), the product x supplier prior, and
    whether each rate was known.
    """
    lots = snap.lots
    recent = lots[lots["fail"].notna() & (lots["sort_h"] > snap.as_of_h - window_h)]
    base = prior_lot_predictor(prior)(None, snap, pending)
    out = pd.DataFrame({"prior": base}, index=pending.index)
    for name, column in (("chamber", "etch_node"), ("dep", "dep_node")):
        rate = pending[column].map(recent.groupby(column)["fail"].mean())
        out[f"{name}_known"] = rate.notna().astype(float)
        out[f"{name}_rate"] = rate.fillna(pd.Series(base, index=pending.index))
    return out[list(LOGISTIC_FEATURES)]


def fit_logistic_lot_model(samples: pd.DataFrame, seed: int = 0):
    """Binomial logistic regression of lot fail fraction on :data:`LOGISTIC_FEATURES`.

    Each lot enters twice, as a failing and a passing row weighted by its fail and
    pass fractions, which is the binomial likelihood of its fail fraction.

    Raises:
        ValueError: If there are no samples.
    """
    from sklearn.linear_model import LogisticRegression

    if samples.empty:
        raise ValueError("no training samples for the logistic lot model")
    x = samples[list(LOGISTIC_FEATURES)].to_numpy(float)
    fail = samples["fail"].to_numpy(float)
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    model.fit(
        np.vstack([x, x]),
        np.r_[np.ones(len(x)), np.zeros(len(x))],
        sample_weight=np.r_[fail, 1.0 - fail] + 1e-9,
    )
    return model


def logistic_lot_predictor(
    model, prior: dict[str, Any], window_h: float = RECENT_WINDOW_H
) -> LotPredictor:
    """Lot-yield predictor from :func:`fit_logistic_lot_model`."""

    def predict(data, snap, pending):
        if pending.empty:
            return np.zeros(0)
        feats = lot_features(snap, pending, prior, window_h)
        return model.predict_proba(feats.to_numpy(float))[:, 1]

    return predict


def lot_yield_rows(
    seed: int,
    scenario: str,
    snap: LineSnapshot,
    full_lots: pd.DataFrame,
    data: Released,
    predictors: dict[str, LotPredictor],
) -> pd.DataFrame:
    """Predicted against true fail fraction of the pending lots at one decision time.

    Returns:
        One row per (model, pending lot): ``seed``, ``scenario``, ``t_h``, ``lot_id``,
        ``etch_node``, ``pred_fail``, ``true_fail``, ``error``.
    """
    pending = pending_lots(snap, full_lots)
    frames = []
    for model, predict in predictors.items():
        pred = np.asarray(predict(data, snap, pending), float)
        frames.append(
            pd.DataFrame(
                {
                    "model": model,
                    "seed": seed,
                    "scenario": scenario,
                    "t_h": snap.as_of_h,
                    "lot_id": pending["lot_id"].to_numpy(),
                    "etch_node": pending["etch_node"].to_numpy(),
                    "pred_fail": pred,
                    "true_fail": pending["true_fail"].to_numpy(float),
                    "error": pred - pending["true_fail"].to_numpy(float),
                }
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarize_lot_yield(rows: pd.DataFrame) -> pd.DataFrame:
    """MAE and RMSE of lot fail fraction by model and scenario (and over all)."""
    everything = rows.assign(scenario="all")
    both = pd.concat([rows, everything], ignore_index=True)
    return (
        both.groupby(["model", "scenario"])["error"]
        .agg(
            mae=lambda e: float(np.mean(np.abs(e))),
            rmse=lambda e: float(np.sqrt(np.mean(e**2))),
            lots="size",
        )
        .reset_index()
    )
