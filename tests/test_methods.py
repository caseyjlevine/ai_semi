"""Control charts, the threshold rule and SPC on hand-built streams."""

from __future__ import annotations

import math

import pytest

from ai_semi.config import load
from ai_semi.context import EventLog, RunContext
from ai_semi.methods.charts import (
    ControlCharts,
    ThresholdRule,
    alpha_to_sigma,
    sigma_to_alpha,
)
from ai_semi.methods.spc import SPC, StatusQuo
from ai_semi.types import Decision, Request, Row


def test_alpha_to_sigma_shewhart_three_sigma():
    assert alpha_to_sigma(0.0027) == pytest.approx(3.0, abs=1e-3)
    assert sigma_to_alpha(alpha_to_sigma(0.01)) == pytest.approx(0.01)


def test_control_chart_ewma_z_matches_hand_value():
    charts = ControlCharts(lam=0.2, phase1_n=8)
    learn = [1, 2, 3, 4, 5, 6, 7, 8]
    assert all(charts.add("C1", "x", v) is None for v in learn)
    mean, sd = 4.5, math.sqrt(sum((v - 4.5) ** 2 for v in learn) / 7)
    assert charts.add("C1", "x", 4.5) == pytest.approx(0.0)
    ewma = 0.2 * 10.0 + 0.8 * 4.5
    assert charts.add("C1", "x", 10.0) == pytest.approx(
        (ewma - mean) / (sd * math.sqrt(0.2 / 1.8))
    )
    charts.reset("C1")
    assert charts.add("C1", "x", 1.0) is None


def test_threshold_rule_moves_alpha_by_verdicts():
    cfg = load("methods")["threshold"]
    logged = []
    rule = ThresholdRule(cfg, 0.0027)
    rule.begin(0.0)
    wrong = Row(
        "maintenance", 5.0, {"kind": "engineer_verdict", "verdict": "no_fault_found"}
    )
    alpha = rule.update(24.0, [wrong], lambda kind, **d: logged.append((kind, d)))
    target = cfg["target_per_week"] * cfg["period_h"] / 168.0
    assert alpha == pytest.approx(0.0027 * math.exp(cfg["step"] * (target - 1)))
    assert logged[0][0] == "threshold" and logged[0][1]["wrong_in_window"] == 1
    calm = rule.update(48.0, [], lambda kind, **d: None)
    assert calm == pytest.approx(alpha * math.exp(cfg["step"] * target))


def test_status_quo_never_requests():
    assert StatusQuo().step(1.0, []).requests == []


def lot_rows(t_h: float, lot: int, chamber: str, value: float) -> list[Row]:
    sensor = Row(
        "sensor",
        t_h,
        {
            "wafer_uid": f"L{lot}.1",
            "lot_id": f"L{lot}",
            "chamber_id": chamber,
            "x_mean": value,
        },
    )
    hist = Row(
        "lot_history",
        t_h,
        {
            "lot_id": f"L{lot}",
            "step": "etch",
            "chamber_id": chamber,
            "tool_id": "T",
            "supplier": "s",
        },
    )
    return [sensor, hist]


def test_spc_alarms_on_a_step_shift_and_names_the_chamber():
    spc = SPC(load("methods"))
    spc.bind(RunContext("spc", None, EventLog()))
    noise = [0.1, -0.2, 0.15, -0.05, 0.0, 0.2, -0.1, 0.05, -0.15, 0.1]
    leads = []
    for lot in range(20):
        value = noise[lot % 10] + (5.0 if lot >= 14 else 0.0)
        leads = spc.step(float(lot), lot_rows(float(lot), lot, "C1", value)).requests
        if lot < 14:
            assert leads == []
    assert leads[0].entity_id == "C1" and leads[0].p_real > 0.99
    assert any(e["kind"] == "alarm" for e in spc.ctx.events.events)


def test_threshold_rule_counts_any_verdict_without_a_fault():
    rule = ThresholdRule(load("methods")["threshold"], 0.0027)
    for verdict in ("real_difference_not_tool_fault", "no_fault_found", "repaired"):
        values = {"kind": "engineer_verdict", "verdict": verdict}
        rule.update(1.0, [Row("maintenance", 1.0, values)], lambda kind, **d: None)
    assert rule.wrong_h == [1.0, 1.0]  # L5: a supplier lead found no tool fault


class Leads(SPC):
    """A stream with a lead on each listed chamber every step; keeps the rows it saw."""

    def __init__(self, name: str, chambers: list[str]) -> None:
        self.name, self.chambers, self.seen = name, chambers, []

    def step(self, now_h: float, rows: list[Row]) -> Decision:
        self.seen += rows
        return Decision(
            [Request("inspect", "etch_chamber", c, 0.5) for c in self.chambers]
        )


def test_human_mode_takes_a_machines_leads_in_turn_and_routes_each_verdict():
    from ai_semi.methods.human import Human

    human = Human(load("methods"))  # the engineer reacts to all three
    human.parts = {
        "spc": Leads("spc", ["C1", "C2"]),
        "fixed_script": Leads("fixed_script", ["C1"]),
        "commonality": Leads("commonality", ["C1", "C3"]),
    }
    taken = []
    for request_id in range(1, 5):
        leads = {r.entity_id: r for r in human.step(float(request_id), []).requests}
        taken.append(leads["C1"].evidence["stream"])
        human.sent(leads["C1"], request_id)
    assert taken == ["spc", "fixed_script", "commonality", "spc"]
    assert [leads[c].evidence["stream"] for c in ("C2", "C3")] == ["spc", "commonality"]
    human.parts["fixed_script"].chambers = []  # its turn, but no lead waiting: skipped
    leads = {r.entity_id: r for r in human.step(5.0, []).requests}
    assert leads["C1"].evidence["stream"] == "commonality"
    wrong = {
        "chamber_id": "C1",
        "kind": "engineer_verdict",
        "verdict": "no_fault_found",
    }
    verdict = Row("maintenance", 6.0, wrong | {"request_id": 2})
    repair = Row("maintenance", 6.0, {"chamber_id": "C1", "kind": "repair"})
    human.step(6.0, [verdict, repair])  # request 2 was the script's lead
    assert [verdict in p.seen for p in human.parts.values()] == [False, True, False]
    assert all(repair in p.seen for p in human.parts.values())
