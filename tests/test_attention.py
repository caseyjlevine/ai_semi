"""The human arm's one engineer per tool, on one alarm or data stream at a
time, and the engineer a tool's chambers share (both arms)."""

from __future__ import annotations

import math

import numpy as np

from ai_semi.config import load
from ai_semi.context import EventLog, RunContext
from ai_semi.engineer import Engineer, tool_of
from ai_semi.methods.attention import stream_of
from ai_semi.methods.fixed_script import FixedScript
from ai_semi.methods.human import Human
from ai_semi.released import ReleasedTables
from ai_semi.types import Decision, Request, Row

A1, A2, B1 = "TA-chamber-A", "TA-chamber-B", "TB-chamber-A"


def human(**settings) -> Human:
    cfg = load("methods")
    cfg = cfg | {"human": cfg["human"] | {"one_at_a_time": True} | settings}
    method = Human(cfg)
    method.bind(RunContext("human", None, EventLog()))
    return method


def alarm(method: Human, t_h: float, chamber: str, z: float = 5.0) -> None:
    method.parts["spc"].alarms.append((t_h, chamber, z, "rf_power_w_mean"))


def inspects(decision: Decision) -> list[str]:
    return [r.entity_id for r in decision.requests if r.kind == "inspect"]


def verdict(t_h: float, chamber: str, request_id: int) -> Row:
    values = {"chamber_id": chamber, "kind": "engineer_verdict"}
    values |= {"verdict": "no_fault_found", "request_id": request_id}
    return Row("maintenance", t_h, values)


def send(method: Human, t_h: float, rows: list[Row], first_id: int) -> list[str]:
    """One step; every lead it gives is sent, as the loop's engineers do."""
    leads = [r for r in method.step(t_h, rows).requests if r.kind == "inspect"]
    for i, lead in enumerate(leads):
        method.sent(lead, first_id + i)
    return [r.entity_id for r in leads]


def test_tool_of_names_an_etch_chambers_tool_and_other_entities_themselves():
    assert tool_of("etch_chamber", A2) == "TA" and tool_of("dep_tool", "D1") == "D1"
    names = ("rf_power_w", "depth", "defect")
    assert stream_of("trace_stats", "rf_power_w_main_etch_slope", names) == "rf_power_w"
    assert stream_of("sensor", "rf_power_w_mean", names) == "rf_power_w"
    assert stream_of("depth", "depth_resid", names) == "depth"
    assert stream_of("defect", "edge_count", names) == "defect"  # its view
    assert stream_of("film", "mean_um", names) == "film"


def test_two_alarms_on_one_tool_give_one_request_now_and_one_after_its_verdict():
    method = human()
    alarm(method, 10.0, A1, 6.0)
    alarm(method, 10.0, A2, 4.0)
    assert send(method, 10.0, [], 1) == [A1]  # acts at once, if free
    assert send(method, 11.0, [], 2) == []  # busy from the alarm to its verdict
    assert send(method, 12.0, [verdict(12.0, A1, 1)], 2) == [A2]  # waited in order


def test_two_tools_do_not_block_each_other():
    method = human()
    alarm(method, 10.0, A1)
    alarm(method, 10.0, B1)
    assert sorted(send(method, 10.0, [], 1)) == [A1, B1]


def test_a_lead_the_loop_still_blocks_lets_the_tools_next_lead_go_first():
    method = human()
    method.set_free(lambda entity, now_h: entity != A1)  # A1 is cooling down
    alarm(method, 10.0, A1, 6.0)
    alarm(method, 10.0, A2, 4.0)
    assert send(method, 10.0, [], 1) == [A2]


def test_a_lead_on_a_cooling_down_entity_waits_for_the_loop_not_in_the_queue():
    method = human()
    blocked_until = {
        A1: 40.0
    }  # a no-fault verdict's block: the loop's, not the engineer's
    method.set_free(lambda entity, now_h: now_h >= blocked_until.get(entity, 0.0))
    for hour in range(10, 40):
        alarm(method, float(hour), A1)
        assert send(method, float(hour), [], 1) == []
    alarm(method, 40.0, A1)
    assert send(method, 40.0, [], 1) == [A1]  # sent when the block ends
    assert not [e for e in method.ctx.events.events if e["kind"] == "lead_dropped"]


class Part:
    """A stream with fixed leads, sweeping every ``every_h`` (like the script)."""

    def __init__(self, leads: list[tuple[str, str, dict]], every_h: float = 8.0):
        self.leads, self.every_h, self.next_sweep_h, self.focus = (
            leads,
            every_h,
            0.0,
            None,
        )
        self.tables = ReleasedTables()

    def step(self, now_h: float, rows: list[Row]) -> Decision:
        if now_h >= self.next_sweep_h:
            self.next_sweep_h = now_h + self.every_h
        return Decision(
            [
                Request("inspect", t, e, 0.5, evidence=dict(ev))
                for t, e, ev in self.leads
            ]
        )


def test_a_lead_waiting_past_the_lead_window_is_dropped_and_not_taken_again():
    method = human()
    spc = Part([("etch_chamber", A1, {"rule": "ewma x"})])
    script = Part([("etch_chamber", A2, {"claim_id": 7})])
    method.parts = {"spc": spc, "fixed_script": script, "commonality": Part([])}
    assert send(method, 0.0, [], 1) == [A1]  # never answered: TA stays busy
    window = load("methods")["spc"]["lead_window_h"]
    for hour in range(1, int(window) + 2):
        assert send(method, float(hour), [], 2) == []
    later = float(window) + 2.0
    assert A2 not in send(method, later, [verdict(later, A1, 1)], 2)
    dropped = [e for e in method.ctx.events.events if e["kind"] == "lead_dropped"]
    assert [(e["data"]["entity_id"], e["data"]["stream"]) for e in dropped] == [
        (A2, "fixed_script")
    ]


def lot(t_h: float, lot_id: str, step: str, chamber: str, tool: str) -> Row:
    values = {"lot_id": lot_id, "step": step, "chamber_id": chamber, "tool_id": tool}
    values |= {"supplier": "s1", "product": "p1", "move_out_h": t_h}
    return Row("lot_history", t_h, values)


def test_each_tool_works_its_streams_in_turn_one_a_sweep_and_none_while_busy():
    method = human()
    streams = load("methods")["human"]["streams"]
    rows = [lot(0.0, "L1", "dep", "D1", "D1"), lot(0.0, "L1", "etch", A1, "TA")]
    focus = []
    for t_h, extra in ((0.0, rows), (8.0, []), (16.0, []), (24.0, [])):
        if t_h == 16.0:
            alarm(method, 15.0, A1)
            send(method, 15.0, [], 1)  # TA busy over the 16 h sweep
        if t_h == 24.0:
            extra = [verdict(17.0, A1, 1)]
        method.step(t_h, extra)
        focus.append(dict(method.attention.focus))
    etch = streams["etch_chamber"]
    assert [f.get("TA") for f in focus] == [etch[0], etch[1], None, etch[2]]
    assert [f["D1"] for f in focus] == streams["dep_tool"] * 2  # film, yield, ...
    assert method.parts["fixed_script"].focus == focus[-1]


def test_commonality_leads_wait_for_their_tools_yield_turn():
    method = human()
    common = Part([("dep_tool", "D1", {"last_low_h": 3.0})])
    script = Part([])
    method.parts = {"spc": Part([]), "fixed_script": script, "commonality": common}
    rows = [lot(0.0, "L1", "dep", "D1", "D1")]
    assert send(method, 0.0, rows, 1) == []  # D1 works its film stream first
    assert send(method, 8.0, [], 1) == ["D1"]  # then yield: commonality's lead


def sensor_rows(until_h: float, shifted: str, from_h: float) -> list[Row]:
    """A lot an hour on each chamber of four etch tools; one chamber's RF power and
    pressure both move up from ``from_h``."""
    rng, rows = np.random.default_rng(0), []
    chambers = [f"T{k}-chamber-{s}" for k in "ABCD" for s in "AB"]
    for hour in range(int(until_h)):
        for c in chambers:
            up = 4.0 if c == shifted and hour >= from_h else 0.0
            for slot in range(2):
                values = {"wafer_uid": f"{c}.{hour}.{slot}", "lot_id": f"{c}.{hour}"}
                values |= {"chamber_id": c, "tool_id": tool_of("etch_chamber", c)}
                values |= {"product": "p1", "end_h": float(hour)}
                values |= {"rf_power_w_mean": rng.normal() + up}
                values |= {"chamber_pressure_mtorr_mean": rng.normal() + up}
                rows.append(Row("sensor", float(hour), values))
    return rows


def test_the_script_screens_only_each_tools_stream_in_focus():
    claimed = {}
    for focus in (None, {"TA": "rf_power_w", "TB": "chamber_pressure_mtorr"}):
        script = FixedScript(load("methods"))
        script.bind(RunContext("fixed_script", None, EventLog()))
        script.focus = focus
        script.step(230.0, sensor_rows(230.0, A1, 206.0))
        claimed[str(focus)] = sorted(
            (c.hyp.entity_id, c.hyp.column) for c in script.checker.claims.values()
        )
    assert claimed["None"] == [
        (A1, "chamber_pressure_mtorr_mean"),
        (A1, "rf_power_w_mean"),
    ]
    assert list(claimed.values())[1] == [(A1, "rf_power_w_mean")]


def test_a_tools_chambers_share_its_engineer_in_both_arms():
    cfg = {"inspect_delay_h": 2.0, "gauge_study_h": 4.0, "engineers_per_machine": 1}
    done = {}
    for per_tool in (False, True):
        engineer = Engineer(cfg | {"per_tool": per_tool})
        for i, chamber in enumerate([A1, A2, B1]):
            engineer.submit(Request("inspect", "etch_chamber", chamber), False, i, 10.0)
        done[per_tool] = sorted((a.entity_id, a.at_h) for a in engineer.due(math.inf))
    assert done[False] == [(A1, 12.0), (A2, 12.0), (B1, 12.0)]
    assert done[True] == [(A1, 12.0), (A2, 14.0), (B1, 12.0)]  # per tool


def test_old_settings_keep_the_machines_turn_order():
    method = human(one_at_a_time=False)
    assert method.attention is None
    alarm(method, 10.0, A1)
    alarm(method, 10.0, A2)
    assert sorted(send(method, 10.0, [], 1)) == [A1, A2]  # every machine at once
