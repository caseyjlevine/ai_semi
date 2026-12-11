"""E4: world models that learn during the run, scored on intervention truth.

World models fit only on data released in the run. For one test
episode this runs each model's in-run chain and scores it at the truth's decision
points:

- **WM2** refits daily, warm-started (:class:`~wm2.wm2_online.OnlineWM2`).
- **WM1** is the in-run WM1 of live runs (``world/online.py``): no model until the
  switch, then daily warm-started refits. WM0 is dropped.
- **Model-free arms:** null and the flow heuristic (both already in-run).
- **Lot yield:** a Beta(1, 1) product x supplier prior, the chamber's recent rate and
  a logistic model, all fitted on this run's released lots only.

Each world model is scored twice:

- ``raw``: its latest fit whenever one exists, the flow heuristic before that;
- deployed (``wm2``): before the switch, WM2's depth head through the fab's depth
  spec (usable from the first fit, before any sort result), the flow
  heuristic before any fit; after the switch, the learned fail head. For lot yield
  the fallback before the switch is chamber-recent.

The switch (MVP, shared with WM1): a model is on once at least ``min_sorted_lots``
lots have a released sort result (``world_model.toml [online]``).

This module is scorer-side: it reads truth. Model code never imports it. The scorer
(intervention truth and its ``evaluate``) and WM1 are passed in, so WM2 imports neither.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from wm2.tables import Released
from wm2.wm2_data import LineEpisode, extract_line, product_family
from wm2.wm2_gate import (
    chamber_predictor,
    chamber_recent_lot_predictor,
    fit_logistic_lot_model,
    flow_predictor,
    logistic_lot_predictor,
    lot_features,
    lot_yield_rows,
    prior_lot_predictor,
)
from wm2.wm2_model import WM2Config
from wm2.wm2_online import OnlineConfig, OnlineWM2, grow_refs, wm2_predictor


# ----------------------------------------------------------- lot baselines
def inrun_lot_prior(lots: pd.DataFrame, a: float = 1.0, b: float = 1.0) -> dict:
    """Beta(a, b) posterior mean of lot fail fraction by product family x supplier.

    Args:
        lots: Lot table known at the time (``fail`` NaN where not yet sorted).
        a: Prior pseudo-count of failing wafers (fraction units).
        b: Prior pseudo-count of passing wafers.

    Returns:
        ``by_group`` and ``overall``, as :func:`~wm2.wm2_gate.fit_lot_prior`.
    """
    known = lots[lots["fail"].notna()]
    key = known["product"].map(product_family) + "|" + known["supplier"]
    grouped = known.groupby(key)["fail"].agg(["sum", "count"])
    return {
        "by_group": {
            str(k): float((row["sum"] + a) / (row["count"] + a + b))
            for k, row in grouped.iterrows()
        },
        "overall": float((known["fail"].sum() + a) / (len(known) + a + b)),
    }


def inrun_logistic(line: LineEpisode, as_of_h: float, every_h: float = 24.0,
                   min_lots: int = 30):  # fmt: skip
    """Logistic lot model fitted on this run's past snapshots only.

    Samples: at every ``every_h`` before ``as_of_h``, the lots then pending (etched,
    not sorted) whose sort is known by ``as_of_h``, with their features at that time.

    Returns:
        The fitted model, or ``None`` with fewer than ``min_lots`` samples.
    """
    known = line.snapshot(as_of_h).lots.set_index("lot_id")["fail"]
    frames = []
    for s in np.arange(every_h, as_of_h, every_h):
        snap = line.snapshot(float(s))
        lots = snap.lots
        pending = lots[(lots["etch_node"] >= 0) & lots["fail"].isna()]
        target = pending["lot_id"].map(known)
        pending = pending[target.notna()]
        if pending.empty:
            continue
        feats = lot_features(snap, pending, inrun_lot_prior(lots))
        frames.append(feats.assign(fail=target[target.notna()].to_numpy(float)))
    if not frames or sum(len(f) for f in frames) < min_lots:
        return None
    return fit_logistic_lot_model(pd.concat(frames, ignore_index=True))


# --------------------------------------------------------------- the chains
@dataclass
class SwitchLog:
    """The switch decided at each WM2 refit, as WM1's (``world/online.py``).

    MVP rule shared with the in-run WM1: the model is on once at least
    ``min_sorted_lots`` lots have a released sort result (``world_model.toml
    [online]``). The log-loss check against the fallback is a refinement not
    built.
    """

    min_sorted_lots: int
    rows: list[dict[str, Any]] = field(default_factory=list)

    def decide(self, now_h: float, data: Released) -> bool:
        """Decide at a refit time from the lots sorted in ``data`` (cut to then)."""
        sort = data.table("sort")
        n_sorted = int(sort["lot_id"].nunique()) if len(sort) else 0
        on = n_sorted >= self.min_sorted_lots
        self.rows.append({"now_h": now_h, "n_sorted_lots": n_sorted, "using_model": on})
        return on

    def on_at(self, as_of_h: float) -> bool:
        """The switch status in force at ``as_of_h``."""
        on = False
        for row in self.rows:
            if row["now_h"] <= as_of_h:
                on = row["using_model"]
        return on


def run_wm2_chain(
    full: Released,
    until_h: float,
    model_cfg: WM2Config,
    online: OnlineConfig,
    min_sorted_lots: int,
    start_h: float = 0.0,
    first_refit_at: float | None = None,
    first_steps: int | None = None,
) -> tuple[OnlineWM2, SwitchLog]:
    """WM2's daily refits up to ``until_h``, with the switch decided at each one.

    Args:
        full: The run's released data (already narrowed with ``since_h`` for an arm
            that may not see earlier data).
        until_h: Last refit time, hours.
        model_cfg: WM2 hyperparameters.
        online: In-run settings.
        min_sorted_lots: The shared switch threshold.
        start_h: The model's start on the timeline, hours (``cold`` in segment 2:
            training cutoffs and refits only after it).
        first_refit_at: First refit time, hours (``data_only``: the segment start,
            on all earlier logs); default ``start_h + online.first_refit_h``.
        first_steps: Steps of the first fit; default ``online.cold_steps``.
    """
    wm2 = OnlineWM2(model_cfg, online, start_h)
    switch = SwitchLog(min_sorted_lots)
    now = start_h + online.first_refit_h if first_refit_at is None else first_refit_at
    while now <= until_h:
        entry = wm2.refit(full, now, steps=None if wm2.fits else first_steps)
        if entry["status"] == "fitted":
            switch.decide(now, full.cut(as_of_h=now))
        now += online.refit_every_h
    return wm2, switch


def run_wm1_chain(
    full: Released, until_h: float, wm_cfg: dict, online_world: Any
) -> tuple[list[tuple[float, Any]], list[dict]]:
    """The in-run WM1 (``OnlineWorld``) stepped through every refit.

    Args:
        full: The run's released data.
        until_h: Last refit time, hours.
        wm_cfg: WM1 config.
        online_world: WM1's in-run class (``OnlineWorld``), passed in.

    Returns:
        ``(time, tracker)`` for each fit (none before WM1 switches on), and its fit
        log with the seconds each refresh took.
    """
    world = online_world(wm_cfg)
    trackers: list[tuple[float, Any]] = []
    log = []
    now = world.refit_every_h
    while now <= until_h:
        started = time.time()
        n_fits = len(world.fits)
        world.refresh(full.cut(as_of_h=now))
        if world.tracker is not None and (
            not trackers or trackers[-1][1] is not world.tracker
        ):
            trackers.append((now, world.tracker))
        for row in world.fits[n_fits:]:
            log.append(row | {"seconds": round(time.time() - started, 2)})
        now += world.refit_every_h
    return trackers, log


def _latest(fits: list[tuple[float, Any]], as_of_h: float):
    best = None
    for t, fit in fits:
        if t <= as_of_h:
            best = fit
    return best


# ---------------------------------------------------------------- one seed
def score_seed(
    seed: int,
    scenario: str,
    full: Released,
    truth: pd.DataFrame,
    model_cfg: WM2Config,
    online: OnlineConfig,
    wm_cfg: dict,
    settings: dict[str, Any],
    scorer: Any,
    online_world: Any = None,
) -> dict[str, Any]:
    """E4 rows for one test episode.

    Args:
        seed: Episode seed.
        scenario: Its scenario (for the rows).
        full: The episode's released data (each model cuts it to its own time).
        truth: Replicate truth rows of this seed.
        model_cfg: WM2 hyperparameters.
        online: WM2 in-run settings.
        wm_cfg: WM0/WM1 config (``load_wm_config``).
        settings: ``intervention``, ``costs``, ``clean_h``, ``repair_h``,
            ``loss_start_prob``, ``decisions``, ``min_sorted_lots``, ``depth_link``
            and optionally ``segment_start_h`` and ``skip_wm1``.
        scorer: The intervention scorer (a module or object with ``evaluate``,
            ``InterventionConfig``, ``null_predictor`` and ``AS_OF_EPS_H``).
        online_world: WM1's in-run class (``OnlineWorld``); needed unless
            ``skip_wm1``.

    Raises:
        ValueError: If WM1 is to be scored but ``online_world`` is not given.

    Returns:
        ``intervention`` and ``lots`` rows, the ``wm2_log``, ``wm1_log`` and
        ``switch`` rows, and ``seconds`` per stage.
    """
    seconds: dict[str, float] = {}
    icfg = settings["intervention"]
    clean_h, repair_h = settings["clean_h"], settings["repair_h"]
    predict_kw = dict(
        horizon_h=icfg["horizon_h"], max_drain_h=icfg["max_drain_h"],
        clean_h=clean_h, repair_h=repair_h,
        loss_start_prob=settings["loss_start_prob"],
    )  # fmt: skip
    times = sorted(float(t) for t in truth["t_h"].unique())
    until = max(times)

    started = time.time()
    wm2, switch = run_wm2_chain(
        full, until, model_cfg, online, settings["min_sorted_lots"]
    )
    seconds["wm2_chain"] = time.time() - started
    # Segment-2 arms of a continued run (fab_start = continue): the main chain is
    # ``carried``; ``cold`` restarts at the boundary on segment-2 data only;
    # ``data_only`` restarts there with fresh weights on all earlier logs.
    segment = settings.get("segment_start_h")
    arms2: dict[str, tuple[OnlineWM2, SwitchLog]] = {}
    if segment is not None and until > segment:
        started = time.time()
        arms2["cold"] = run_wm2_chain(
            full.cut(since_h=segment), until, model_cfg, online,
            settings["min_sorted_lots"], start_h=segment,
        )  # fmt: skip
        seconds["wm2_cold_chain"] = time.time() - started
        started = time.time()
        arms2["data_only"] = run_wm2_chain(
            full, until, model_cfg, online, settings["min_sorted_lots"],
            first_refit_at=segment, first_steps=online.data_only_steps,
        )  # fmt: skip
        seconds["wm2_data_only_chain"] = time.time() - started

    started = time.time()
    if not settings.get("skip_wm1") and online_world is None:
        raise ValueError("scoring WM1 needs online_world (or settings skip_wm1)")
    wm1_fits, wm1_log = (
        ([], [])
        if settings.get("skip_wm1")
        else run_wm1_chain(full, until, wm_cfg, online_world)
    )
    seconds["wm1_chain"] = time.time() - started

    flow = flow_predictor(icfg["horizon_h"], clean_h, repair_h)
    wm2_cache: dict[tuple, Any] = {}
    wm1_cache: dict[int, Any] = {}

    depth_link = settings.get("depth_link")

    def wm2_getter(chain: OnlineWM2, linked: bool = False):
        def get(as_of_h: float):
            fit = chain.at(as_of_h)
            if fit is None:
                return None
            key = (id(chain), linked, round(as_of_h, 6))
            if key not in wm2_cache:
                wm2_cache[key] = wm2_predictor(
                    fit, full, as_of_h, **predict_kw,
                    depth_link=depth_link if linked else None,
                ).intervention_predictor()  # fmt: skip
            return wm2_cache[key]

        return get

    def deployed(chain: OnlineWM2, rule: SwitchLog):
        """Before the switch the depth link (once fitted), after it the fail head."""
        learned, linked = wm2_getter(chain), wm2_getter(chain, linked=True)

        def predict(data, as_of_h, entity, entity_type, spec):
            if rule.on_at(as_of_h):
                model = learned(as_of_h)
            else:
                model = linked(as_of_h) if depth_link else None
            model = model if model is not None else flow
            return model(data, as_of_h, entity, entity_type, spec)

        return predict

    def wm1_at(as_of_h: float):
        tracker = _latest(wm1_fits, as_of_h)
        if tracker is None:  # before WM1 switches on: the no-world-model input
            return None
        if id(tracker) not in wm1_cache:
            wm1_cache[id(tracker)] = chamber_predictor(
                tracker, icfg["horizon_h"], clean_h, repair_h
            )
        return wm1_cache[id(tracker)]

    def arm(get, rule: SwitchLog | None):
        def predict(data, as_of_h, entity, entity_type, spec):
            model = get(as_of_h)
            use = model is not None and (rule is None or rule.on_at(as_of_h))
            return (model if use else flow)(data, as_of_h, entity, entity_type, spec)

        return predict

    predictors = {
        "null": scorer.null_predictor(clean_h),
        "flow": flow,
        "wm2_raw": arm(wm2_getter(wm2), None),
        "wm2": deployed(wm2, switch),
        "wm1": arm(wm1_at, None),
    }
    for name, (chain, rule) in arms2.items():
        predictors[f"wm2_{name}_s2"] = deployed(chain, rule)
    started = time.time()
    intervention = scorer.evaluate(
        truth, predictors, lambda _: full, scorer.InterventionConfig.from_dict(icfg),
        settings["costs"],
    )  # fmt: skip
    seconds["intervention_scoring"] = time.time() - started

    started = time.time()
    lots = _lot_rows(
        seed, scenario, full, times, wm2, switch, predict_kw, scorer.AS_OF_EPS_H
    )
    seconds["lot_scoring"] = time.time() - started
    days = intervention["t_h"] / 24.0
    return {
        "intervention": intervention.assign(day=days),
        "lots": lots.assign(day=lots["t_h"] / 24.0) if len(lots) else lots,
        "wm2_log": pd.DataFrame(wm2.log).assign(seed=seed),
        "wm1_log": pd.DataFrame(wm1_log).assign(seed=seed),
        "switch": pd.DataFrame(switch.rows).assign(seed=seed),
        "seconds": {k: round(v, 1) for k, v in seconds.items()},
    }


def _lot_rows(
    seed, scenario, full, times, wm2, switch, predict_kw, as_of_eps_h
) -> pd.DataFrame:
    """Lot-yield rows at each decision time (minus the scorer's ``as_of_eps_h``),
    every model fitted in-run."""
    refs_full = grow_refs(full, None, 1)
    full_lots = extract_line(full, refs_full).snapshot().lots
    frames = []
    for t in times:
        as_of = t - as_of_eps_h
        data = full.cut(as_of_h=as_of)
        refs = grow_refs(data, None, 1)
        if refs is None:
            continue
        line = extract_line(data, refs, int(math.ceil(as_of)))
        snap = line.snapshot(as_of)
        prior = inrun_lot_prior(snap.lots)
        logistic = inrun_logistic(line, as_of)
        chamber = chamber_recent_lot_predictor(prior)
        predictors = {
            "prior": prior_lot_predictor(prior),
            "chamber_recent": chamber,
            "logistic": logistic_lot_predictor(logistic, prior)
            if logistic is not None
            else prior_lot_predictor(prior),
        }
        fit = wm2.at(as_of)
        if fit is not None:
            model = wm2_predictor(fit, full, as_of, **predict_kw).lot_predictor()
            predictors["wm2_raw"] = model
            predictors["wm2"] = model if switch.on_at(as_of) else chamber
        else:
            predictors["wm2_raw"] = predictors["wm2"] = chamber
        frames.append(lot_yield_rows(seed, scenario, snap, full_lots, data, predictors))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
