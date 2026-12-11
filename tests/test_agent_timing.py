"""The agents around the clock (trip wakes uncapped, a sweep every few hours),
claims checked on short windows per view, and continuing block 4 on the new timing."""

from __future__ import annotations

import json

import pytest

from ai_semi.agents.agent import Budgets
from ai_semi.agents.team import AgentTeam
from ai_semi.config import load
from ai_semi.context import EventLog, RunContext
from ai_semi.job import Job
from ai_semi.methods.checker import Checker, Hypothesis
from ai_semi.released import ReleasedTables

NEW_TIMING = {"sweep_every_h": 4.0}


def team(team_cfg: dict, budgets: dict | None = None) -> AgentTeam:
    agents = load("agents", {"team": team_cfg, "budgets": budgets or {}})
    method = AgentTeam(load("methods") | {"agents": agents})
    method.bind(RunContext("agents", None, EventLog()))
    return method


def wakes(method: AgentTeam) -> list[tuple[float, str]]:
    events = method.ctx.events.events
    return [(e["t_h"], e["data"]["why"]) for e in events if e["kind"] == "wake"]


def refused_trips(method: AgentTeam) -> int:
    events = method.ctx.events.events
    why = "trigger wakes per week"
    return sum(e["kind"] == "budget" and e["data"]["refused"] == why for e in events)


def test_trip_wakes_have_no_weekly_limit_when_uncapped():
    cfg = load("agents")["budgets"] | {"trigger_wakes_per_week": 8}
    capped, uncapped = Budgets(cfg), Budgets(cfg | {"cap_trip_wakes": False})
    assert sum(capped.trigger(0.0) for _ in range(100)) == 2  # a quarter open
    assert all(uncapped.trigger(0.0) for _ in range(100))


def test_every_trip_wakes_the_team_and_sweeps_come_every_4_h():
    method = team(NEW_TIMING, {"cap_trip_wakes": False})
    for hour in range(1, 49):
        if hour % 4 != 0:  # a watch-chart trip every other hour
            method.watch.alarms.append((float(hour), "C1", 5.0, "x_mean"))
        method.ctx.now_h = float(hour)  # as the loop sets it
        method.step(float(hour), [])
    got = wakes(method)
    assert [t for t, why in got if why == "sweep"] == [
        float(h) for h in range(4, 49, 4)
    ]
    assert len([t for t, why in got if why == "trip"]) == 36  # none refused
    assert refused_trips(method) == 0


def test_old_timing_sweeps_once_a_shift_and_caps_trips():
    method = team({}, {})
    for hour in range(1, 49):
        method.watch.alarms.append((float(hour), "C1", 5.0, "x_mean"))
        method.ctx.now_h = float(hour)  # as the loop sets it
        method.step(float(hour), [])
    got = wakes(method)
    assert [t for t, why in got if why == "sweep"] == [24.0, 48.0]
    trips = len([t for t, why in got if why == "trip"])
    assert trips + refused_trips(method) == 46 and refused_trips(method) > 0


def test_a_restored_sweep_from_a_slower_cadence_comes_within_the_new_interval():
    old = team({})  # block 4: a sweep a day
    old.now_h, old.next_sweep_h = 100.0, 120.0
    method = team(NEW_TIMING)
    method.load(old.state())
    assert method.next_sweep_h == pytest.approx(104.0)


def test_claims_are_checked_on_8_h_windows_and_depth_on_24_h_never_reusing_evidence():
    cfg = load("methods")["checker"] | {
        "window_h": 8.0,
        "view_window_h": {"depth": 24.0},
    }
    checker = Checker(cfg)
    tables, quiet = ReleasedTables(), lambda *a, **k: None
    for view, column in (("sensor", "x_mean"), ("depth", "depth_resid")):
        hyp = Hypothesis(view, column, "etch_chamber", "chamber_id", "C1", 1, 90.0)
        checker.register(hyp, tables, 100.0, quiet)
    checker.evaluate(tables, 148.0, 0.05, quiet)
    spans = {
        c.hyp.view: [(w["window_start_h"], w["window_end_h"]) for w in c.windows]
        for c in checker.claims.values()
    }
    assert spans["sensor"] == [(100.0 + 8 * k, 108.0 + 8 * k) for k in range(6)]
    assert spans["depth"] == [(100.0, 124.0), (124.0, 148.0)]


def continued_job(tmp_path, cfg_now: dict, cfg_before: dict) -> Job:
    """A job continuing a finished run whose provenance holds ``cfg_before``."""
    later = Job(
        cfg_now | {"run": {"job": {"continue_from": "old", "dev": True}}}, tmp_path
    )
    folder = tmp_path / "runs" / "old"
    for arm in later.cfg["run"]["job"]["arms"]:
        (folder / arm / "sealed").mkdir(parents=True)
        (folder / arm / "state.pkl").write_bytes(b"")
    truth = {"horizon_h": 48.0}
    (folder / "status_quo" / "sealed" / "truth.json").write_text(json.dumps(truth))
    (folder / "provenance.json").write_text(json.dumps({"config": cfg_before}))
    (folder / "score.json").write_text("{}")  # finished: a block continuation
    return later


def test_a_continuation_of_block_4_takes_the_new_timing_and_maps_it(tmp_path):
    new = {"window_h": 8.0, "view_window_h": {"depth": 24.0}}
    now = {"methods": {"checker": new, "human": {"one_at_a_time": True}}}
    before = json.loads(json.dumps(Job({}, tmp_path / "x").cfg))
    del before["methods"]["human"], before["methods"]["checker"]["view_window_h"]
    later = continued_job(tmp_path / "a", now, before)
    mapped = later.carried()["settings_mapped"]
    assert any("methods.checker.window_h: 24.0 -> 8.0" in m for m in mapped)
    assert any("methods.human.one_at_a_time: False -> True" in m for m in mapped)
    before["methods"]["spc"]["lead_window_h"] = 12.0  # anything else still stops it
    later = continued_job(tmp_path / "b", now, before)
    with pytest.raises(ValueError, match=r"other \['methods'\] settings"):
        later.carried()
