"""WM2Ranker in one child process (wm2 loads torch): contract, fit, ranking and a
continued run. WM2 fits small here (wiring, not training)."""

from __future__ import annotations

import dataclasses
import pickle

import pytest

from ai_semi.config import load
from ai_semi.context import EventLog, RunContext
from ai_semi.types import Request

SMALL = {"min_sorted_lots": 5, "min_link_readings": 10, "model": {"members": 1}}
SMALL["online"] = {"members": 1, "cold_steps": 5, "steps_per_refit": 2}
SMALL["online"] |= {"first_refit_h": 6.0, "min_filter_h": 6, "min_rollout_h": 6}
SMALL["online"] |= {"min_ref_values": 3}
DAYS = 7


def _run(make_fab) -> dict:
    from ai_semi.rankers import ThroughputRanker
    from ai_semi.wm2_ranker import MODELLED, WM2Ranker

    ranker_cfg = load("run")["ranker"]
    cfg = ranker_cfg | {"fab": load("fab"), "wm2": ranker_cfg["wm2"] | SMALL}
    fab, ranker, base = make_fab(days=DAYS + 1.0), WM2Ranker(cfg), ThroughputRanker(cfg)
    ranker.bind(RunContext("t", None, EventLog()))
    ids = {e["kind"]: e["id"] for e in fab.entities()}  # one id per kind
    out = {"kept": True, "ordered": True}

    def leads(hour: int) -> list[Request]:
        if hour % 6:
            return []
        return [Request("inspect", k, i, 0.5) for k, i in ids.items()]

    for hour in range(1, DAYS * 24 + 1):
        rows, requests = fab.advance(1.0), leads(hour)
        ranked = ranker.rank(float(hour), requests, rows)
        order = base.rank(float(hour), [dataclasses.replace(r) for r in requests], rows)
        slots = [
            [i for i, r in enumerate(x) if r.entity_type not in MODELLED]
            for x in (ranked, order)
        ]
        out["kept"] &= slots[0] == slots[1]
        scored = [r.wafers_at_risk for r in ranked if r.entity_type in MODELLED]
        out["ordered"] &= scored == sorted(scored, reverse=True)
    out["fitted"] = ranker.model.fitted(DAYS * 24.0)
    later = WM2Ranker(cfg)  # a continued run, from the pickle
    later.load(pickle.loads(pickle.dumps(ranker.state())))
    later.bind(RunContext("t", None, EventLog()))
    out["fitted_at_once"] = later.model.fitted(DAYS * 24.0 + 1.0)
    for hour in range(DAYS * 24 + 1, (DAYS + 1) * 24 + 1):
        later.rank(float(hour), leads(hour), fab.advance(1.0))
    out["later_fits"] = [
        e["data"] for e in later.ctx.events.events if e["kind"] == "wm_fit"
    ]
    t_now = (DAYS + 1) * 24.0
    info = later.inspect_entity(t_now, ids["scanner"], "scanner")
    out["scanner_covered"] = bool(info.get("covered"))
    mit = later.best_mitigation(
        t_now,
        Request("inspect", "etch_chamber", ids["etch_chamber"], 0.9, 50.0),
        2.0,
        1000.0,
        300.0,
    )
    out["mitigation_ok"] = mit in ("none", "hold", "reroute")
    sensor = later.tables.table("sensor")
    recent = sensor[
        (sensor["chamber_id"] == ids["etch_chamber"])
        & (sensor["known_at_h"] > t_now - 24.0)
    ]
    picked_c = later.pick_metrology_chamber(t_now, sensor)
    picked_w = later.pick_metrology_wafers(
        t_now, ids["etch_chamber"], sensor, recent, 2
    )
    out["metrology_ok"] = bool(picked_c) and len(picked_w) > 0
    return out


@pytest.mark.slow
def test_wm2_ranker_reorders_scored_leads_fits_and_carries_on(make_fab, in_child):
    out = in_child(_run, make_fab, timeout_s=1500.0)
    assert out["kept"] and out["ordered"] and out["fitted"] and out["fitted_at_once"]
    assert out["scanner_covered"] and out["mitigation_ok"] and out["metrology_ok"]
    fitted = [f for f in out["later_fits"] if f["status"] == "fitted"]
    assert fitted and fitted[0]["n_sorted_lots"] > 0, out["later_fits"]
