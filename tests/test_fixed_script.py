"""compare, choose_wafers, the Checker and the FixedScript on synthetic rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_semi.config import load
from ai_semi.context import EventLog, RunContext
from ai_semi.methods.checker import Checker, Hypothesis
from ai_semi.methods.fixed_script import FixedScript
from ai_semi.methods.helpers import choose_wafers, compare
from ai_semi.released import ReleasedTables
from ai_semi.types import Row

CHAMBERS = [f"C{i}" for i in range(8)]


def sensor_rows(
    shift: dict[str, float],
    start_h: float,
    end_h: float,
    seed=0,
    shift_from_h: float = 200.0,
    chambers: list[str] = CHAMBERS,
):
    """Two wafers per chamber per hour (one lot each hour), x ~ N(0, 1) + shift
    from ``shift_from_h`` on the shifted chambers."""
    rng, rows = np.random.default_rng(seed), []
    for hour in np.arange(start_h, end_h):
        for c in chambers:
            for slot in range(2):
                x = rng.normal() + (shift.get(c, 0.0) if hour >= shift_from_h else 0.0)
                uid = f"{c}.{hour:.0f}.{slot}"
                values = {"wafer_uid": uid, "lot_id": f"{c}.{hour:.0f}"}
                values |= {"chamber_id": c, "x_mean": x, "product": "p1", "end_h": hour}
                rows.append(Row("sensor", float(hour), values))
    return rows


def tables_with(rows: list[Row]) -> ReleasedTables:
    tables = ReleasedTables()
    tables.add(rows)
    return tables


def quiet(*args, **kwargs) -> None:
    pass


def test_compare_subtracts_fleet_median_change():
    rows = sensor_rows({c: 1.0 for c in CHAMBERS} | {"C3": 4.0}, 0.0, 260.0)
    frame = tables_with(rows).table("sensor")
    out = compare(frame, "chamber_id", "x_mean", 210.0, 234.0)
    assert out.loc["C3", "change"] == pytest.approx(4.0, abs=0.4)
    assert out.loc["C3", "statistic"] == pytest.approx(3.0, abs=0.4)
    assert out.loc["C1", "statistic"] == pytest.approx(0.0, abs=0.4)
    assert out.loc["C3", "z"] > 10 and abs(out.loc["C1", "z"]) < 4


def test_choose_wafers_picks_highest_expected_improvement():
    seen_x = np.linspace(0, 1, 20)[:, None]
    seen_y = seen_x[:, 0] * 2.0
    new_x = np.array([[-1.0], [0.5], [1.2]])
    # upward extrapolation first; the well-measured middle (no gain) last
    assert choose_wafers(seen_x, seen_y, new_x, 3) == [2, 0, 1]
    assert choose_wafers(seen_x[:1], seen_y[:1], new_x, 2) == [0, 1]


def test_checker_accepts_planted_shift():
    tables = tables_with(sensor_rows({"C3": 3.0}, 0.0, 320.0))
    checker = Checker(load("methods")["checker"])
    hyp = Hypothesis("sensor", "x_mean", "etch_chamber", "chamber_id", "C3", 1, 200.0)
    claim = checker.register(hyp, tables, 220.0, quiet)
    assert len(claim.null) >= 40
    assert checker.register(hyp, tables, 221.0, quiet) is None  # already committed
    accepted = checker.evaluate(tables, 320.0, 0.05, quiet)
    assert accepted == [claim] and claim.p_real > 0.95
    assert claim.windows[0]["window_start_h"] == 220.0


def test_checker_rejects_null_at_expiry():
    tables = tables_with(sensor_rows({}, 0.0, 400.0))
    checker = Checker(load("methods")["checker"])
    hyp = Hypothesis("sensor", "x_mean", "etch_chamber", "chamber_id", "C3", 1, 200.0)
    claim = checker.register(hyp, tables, 220.0, quiet)
    assert checker.evaluate(tables, 400.0, 0.05, quiet) == []
    assert claim.status == "rejected" and claim.e_value < 20


@pytest.mark.parametrize("fleet", [8, 2])  # etch chambers; the smallest fleet, gauges
def test_checker_claim_on_the_smallest_null_passes_before_it_expires(fleet):
    """At a run's start a claim's null is empty. A claim whose every
    window beats its whole null passes before it expires, whatever the fleet."""
    rows = sensor_rows(
        {"C1": 8.0}, 0.0, 480.0, shift_from_h=12.0, chambers=CHAMBERS[:fleet]
    )
    cfg = load("methods")["checker"]
    checker = Checker(cfg)
    hyp = Hypothesis("sensor", "x_mean", "etch_chamber", "chamber_id", "C1", 1, 12.0)
    known = tables_with([r for r in rows if r.known_at_h < 14.0])
    claim = checker.register(hyp, known, 14.0, quiet)
    assert len(claim.null) == 0  # no past window has an earlier level yet
    assert checker.evaluate(tables_with(rows), 480.0, 0.05, quiet) == [claim]
    assert claim.windows[-1]["window_end_h"] <= checker.expires_h(claim)  # deciding
    null_n = np.array([w["null_n"] for w in claim.windows])
    best = cfg["kappa"] * (1 + null_n) ** (1 - cfg["kappa"])  # p = 1 / (1 + null_n)
    assert [w["e"] for w in claim.windows] == pytest.approx(np.minimum(best, 20**0.5))
    # Only the other entities' windows join the null, never the claimed one's own
    assert [w["null_n"] for w in claim.windows[:2]] == [fleet - 1, 2 * (fleet - 1)]


def test_checker_open_claim_gets_exactly_expire_h_of_windows():
    """From 12.6869... h, five 24 h steps sum to just under +120 h in floating point;
    the claim still expires after its fifth window (runs showed sixth windows)."""
    tables = tables_with(sensor_rows({}, -400.0, 200.0))
    cfg = load("methods")["checker"]
    checker = Checker(cfg)
    hyp = Hypothesis("sensor", "x_mean", "etch_chamber", "chamber_id", "C3", 1, 0.0)
    claim = checker.register(hyp, tables, 12.686921833890397, quiet)
    assert checker.evaluate(tables, 200.0, 0.05, quiet) == []
    assert claim.status == "rejected" and claim.clock_h == claim.registered_h
    assert len(claim.windows) == cfg["expire_h"] / cfg["window_h"]


def run_script(rows: list[Row], until_h: float, extra: list[Row] = ()):
    method = FixedScript(load("methods"))
    method.bind(RunContext("fixed_script", None, EventLog()))
    decisions = []
    for t in np.arange(8.0, until_h + 1, 8.0):
        batch = [r for r in rows if t - 8.0 < r.known_at_h <= t]
        batch += [r for r in extra if t - 8.0 < r.known_at_h <= t]
        decisions.append(method.step(float(t), batch))
    return method, decisions


def test_fixed_script_leads_on_shifted_chamber_and_verdict_ends_it():
    rows = sensor_rows({"C3": 3.0}, 0.0, 330.0)
    method, decisions = run_script(rows, 328.0)
    leads = [r for r in decisions[-1].requests if r.kind == "inspect"]
    assert [r.entity_id for r in leads] == ["C3"] and leads[0].p_real > 0.95
    kinds = [e["kind"] for e in method.ctx.events.events]
    assert {"alarm", "claim", "check"} <= set(kinds)
    verdict = {"chamber_id": "C3", "kind": "engineer_verdict", "verdict": "repaired"}
    after = method.step(336.0, [Row("maintenance", 330.0, verdict | {"request_id": 1})])
    assert [r for r in after.requests if r.kind == "inspect"] == []


def test_fixed_script_no_fault_no_lead():
    _, decisions = run_script(sensor_rows({}, 0.0, 330.0, seed=4), 328.0)
    assert all(r.kind != "inspect" for d in decisions for r in d.requests)


def test_fixed_script_asks_gp_ei_metrology():
    rows = sensor_rows({}, 0.0, 40.0)
    depth = []
    for r in rows[::7]:
        v = {"wafer_uid": r.values["wafer_uid"], "lot_id": r.values["lot_id"]}
        v |= {"kind": "etch_depth", "metrology_tool_id": "G1", "requested": False}
        v |= {
            "measured_h": r.known_at_h + 1,
            "mean_um": 1.0 + 0.01 * r.values["x_mean"],
        }
        depth.append(Row("metrology", r.known_at_h + 1, v))
    _, decisions = run_script(rows, 40.0, depth)
    asked = [r for d in decisions for r in d.requests if r.kind == "metrology"]
    assert asked and all(len(r.uids) == 3 for r in asked)
    assert pd.Series([u for r in asked for u in r.uids]).is_unique
