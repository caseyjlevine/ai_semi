"""Orchestrator and Engineer on a fake source: timing, cool-downs, holds, think time."""

from __future__ import annotations

import pickle

import pytest

from ai_semi.context import EventLog, RunContext
from ai_semi.engineer import Engineer
from ai_semi.interfaces import Method, Ranker, Source
from ai_semi.orchestrator import Orchestrator
from ai_semi.types import Action, Decision, Request, Row

LOOP = {
    "step_h": 1.0,
    "top_k": 5,
    "inspect_window_h": 2.0,
    "recommend_cooldown_h": 24.0,
    "false_lead_cooldown_h": 48.0,
    "wafer_cost_usd": 1000.0,
    "tool_hour_cost_usd": 300.0,
}


class FakeSource(Source):
    """A clock; every inspection is answered "no fault found"."""

    name = "fake"

    def __init__(self, horizon_h: float) -> None:
        self.t, self.end, self.acts, self.out = 0.0, horizon_h, [], []

    def now_h(self) -> float:
        return self.t

    @property
    def horizon_h(self) -> float:
        return self.end

    def advance(self, dt_h: float) -> list[Row]:
        self.t = min(self.t + dt_h, self.end)
        ready, self.out = (
            [r for r in self.out if r.known_at_h <= self.t],
            [r for r in self.out if r.known_at_h > self.t],
        )
        return ready

    def act(self, action: Action) -> None:
        self.acts.append((self.t, action))
        if action.kind == "inspect":
            verdict = {
                "chamber_id": action.entity_id,
                "kind": "engineer_verdict",
                "verdict": "no_fault_found",
                "request_id": action.request_id,
            }
            self.out.append(Row("maintenance", self.t, verdict))

    def extend(self, segment: dict) -> float:
        return self.end

    def finish(self, folder: str) -> None:
        return None


class Always(Method):
    name = "always"

    def __init__(self, think_s: float = 0.0) -> None:
        self.think_s, self.seen = think_s, []

    def step(self, now_h: float, rows: list[Row]) -> Decision:
        self.seen.append((now_h, rows))
        return Decision([Request("inspect", "etch_chamber", "C1", 0.9)], self.think_s)


class Flat(Ranker):
    name = "flat"

    def rank(self, now_h, requests, rows):
        for r in requests:
            r.wafers_at_risk = 100.0
        return requests


def run(horizon_h: float, think_s: float = 0.0):
    source, events = FakeSource(horizon_h), EventLog()
    loop = Orchestrator(
        source,
        Always(think_s),
        Flat(),
        Engineer({"inspect_delay_h": 2.0, "gauge_study_h": 4.0}),
        RunContext("a", None, events),
        LOOP,
    )
    loop.run()
    return source, events.events


def test_engineer_queues_one_inspection_at_a_time():
    engineer = Engineer({"inspect_delay_h": 2.0, "gauge_study_h": 4.0})
    engineer.submit(Request("inspect", "etch_chamber", "C1"), True, 1, 10.0)
    engineer.submit(Request("inspect", "metrology_tool", "G1"), False, 2, 10.0)
    assert engineer.next_due_h() == 10.0
    first = engineer.due(10.0)
    assert [(a.kind, a.request_id) for a in first] == [("hold", 1)]
    assert engineer.next_due_h() == 12.0
    assert [(a.kind, a.at_h) for a in engineer.due(100.0)] == [
        ("inspect", 12.0),
        ("inspect", 16.0),
    ]


def test_orchestrator_cooldowns_space_requests():
    source, events = run(120.0)
    sent = [e["t_h"] for e in events if e["kind"] == "request"]
    # 0 h request, verdict at 2 h blocks C1 until 50 h, the next request at 50 h, ...
    assert sent == pytest.approx([1.0, 51.0, 101.0])
    assert all(
        e["data"]["verdict"] == "no_fault_found"
        for e in events
        if e["kind"] == "verdict"
    )


def test_orchestrator_hold_rule_and_engineer_timing():
    source, events = run(10.0)
    holds = [(t, a) for t, a in source.acts if a.kind == "hold"]
    inspects = [(t, a) for t, a in source.acts if a.kind == "inspect"]
    # 0.9 x 100 wafers x $1,000 >= 2 h x $300, so the request holds the chamber.
    assert holds[0][0] == pytest.approx(1.0) and holds[0][1].until_h == pytest.approx(
        3.0
    )
    assert inspects[0][0] == pytest.approx(3.0)


def test_orchestrator_charges_think_time_before_acting():
    source, events = run(6.0, think_s=1800.0)
    first = next(e for e in events if e["kind"] == "request")
    assert first["t_h"] == pytest.approx(1.5)


def test_orchestrator_logs_start_and_step_counts():
    _, events = run(5.0)
    assert events[0]["kind"] == "start"
    steps = [e for e in events if e["kind"] == "step"]
    assert sum(sum(e["data"]["rows"].values()) for e in steps) == sum(
        1 for e in events if e["kind"] == "verdict"
    )


def loop_on(source, method, events=None) -> Orchestrator:
    return Orchestrator(
        source,
        method,
        Flat(),
        Engineer({"inspect_delay_h": 2.0, "gauge_study_h": 4.0}),
        RunContext("a", None, events or EventLog()),
        LOOP,
    )


def test_loop_state_carries_request_ids_cooldowns_and_the_engineer_queue():
    first = loop_on(FakeSource(55.0), Always(think_s=7200.0))
    first.run()
    assert first.request_id == 2 and first.engineer.queue  # an inspection pending
    second = loop_on(FakeSource(100.0), Always())
    second.load(first.state())  # GPU MVP run B restarted request ids at 1
    assert (second.request_id, second.sent) == (first.request_id, first.sent)
    assert second.blocked_until == first.blocked_until
    assert second.engineer.queue == first.engineer.queue
    assert second.engineer.busy == first.engineer.busy
    assert second.last_ranked == []  # the next job's first leads event is logged


def test_loop_state_carries_rows_released_while_the_method_thinks_past_the_end():
    # 100 rows at 0.1 ... 10.0 h, 0.5 h of thinking a
    # step; continued at 3 and 6 h, the method got 90 (2.6-3.0 h and 5.6-6.0 h lost)
    class Thinks(Always):  # no requests, so the engineer never moves a step
        def step(self, now_h: float, rows: list[Row]) -> Decision:
            super().step(now_h, rows)
            return Decision([], self.think_s)

    def rows_seen(stops: list[float]) -> int:
        source, method, saved = FakeSource(stops[0]), Thinks(think_s=1800.0), None
        source.out = [Row("sensor", k / 10, {}) for k in range(1, 101)]
        for stop in stops:  # a continued job: a new loop on the last one's state.pkl
            source.end, loop = stop, loop_on(source, method)
            if saved is not None:
                loop.load(saved)
            loop.run()
            saved = pickle.loads(pickle.dumps(loop.state()))
        return sum(r.source == "sensor" for _, rows in method.seen for r in rows)

    assert rows_seen([10.0]) == 100
    assert rows_seen([3.0, 6.0, 10.0]) == 100
    older = loop_on(FakeSource(3.0), Always()).state()
    del older["carry"]  # a state.pkl saved before rows were carried still loads
    loop_on(FakeSource(6.0), Always()).load(older)


def test_hold_only_for_entities_the_engineer_can_hold():
    loop = loop_on(FakeSource(1.0), Always())
    big = {"p_real": 1.0, "wafers_at_risk": 1e6}
    supplier = Request("inspect", "supplier", "sup_3", **big)
    assert loop._hold(Request("inspect", "etch_chamber", "C1", **big))
    assert not loop._hold(supplier)  # GPU MVP run A: a supplier lead said hold


def test_due_inspection_acts_on_time_while_the_method_thinks():
    source = FakeSource(20.0)
    loop_on(source, Always(think_s=5 * 3600.0)).run()
    # request at 6 h (1 h + 5 h thinking), hold at 6 h, inspection due at 8 h
    inspect = next(t for t, a in source.acts if a.kind == "inspect")
    assert inspect == pytest.approx(8.0)


def test_loop_logs_claims_a_continued_method_carries():
    import numpy as np

    from ai_semi.config import load
    from ai_semi.methods.checker import Checker, Claim, Hypothesis

    class Carrying(Always):
        def __init__(self) -> None:
            super().__init__()
            self.checker = Checker(load("methods")["checker"])
            hyp = Hypothesis("sensor", "x", "etch_chamber", "chamber_id", "C1", 1, 0.0)
            self.checker.claims[4] = Claim(4, hyp, 0.0, 0.0, np.array([]))

    events = EventLog()
    loop_on(FakeSource(2.0), Carrying(), events).run()
    claims = [e["data"] for e in events.events if e["kind"] == "claim"]
    assert [(c["claim_id"], c["carried"]) for c in claims] == [(4, True)]


def test_any_verdict_without_a_fault_blocks_the_entity():
    loop = loop_on(FakeSource(1.0), Always())
    for entity, verdict in (
        ("sup_3", "real_difference_not_tool_fault"),
        ("C2", "repaired"),
    ):
        values = {"chamber_id": entity, "verdict": verdict, "request_id": 1}
        loop._verdict(Row("maintenance", 5.0, values))
    # L5: GPU MVP run A could inspect the same supplier every 24 h
    assert loop.blocked_until == {"sup_3": 5.0 + LOOP["false_lead_cooldown_h"]}


def test_engineers_per_machine_never_make_machines_wait_for_each_other():
    cfg = {"inspect_delay_h": 2.0, "gauge_study_h": 4.0}
    done = {}
    for per_machine in (0, 2):  # 0: the fab's one engineer (the MVP runs)
        engineer = Engineer(cfg | {"engineers_per_machine": per_machine})
        for i, chamber in enumerate(["C1", "C2", "C1", "C1"]):
            request = Request("inspect", "etch_chamber", chamber)
            engineer.submit(request, False, i + 1, 10.0)
        done[per_machine] = [(a.entity_id, a.at_h) for a in engineer.due(100.0)]
    assert done[0] == [("C1", 12.0), ("C2", 14.0), ("C1", 16.0), ("C1", 18.0)]
    assert sorted(done[2]) == [("C1", 12.0), ("C1", 12.0), ("C1", 14.0), ("C2", 12.0)]


class TwoLeads(Method):
    name = "two_leads"

    def step(self, now_h: float, rows: list[Row]) -> Decision:
        return Decision([Request("inspect", "etch_chamber", c, 0.9) for c in "AB"])


def test_machine_engineers_take_every_machines_lead_in_the_same_step():
    sent = {}
    for per_machine in (0, 1):
        source, events = FakeSource(3.0), EventLog()
        cfg = {"inspect_delay_h": 2.0, "gauge_study_h": 4.0}
        engineer = Engineer(cfg | {"engineers_per_machine": per_machine})
        ctx = RunContext("a", None, events)
        Orchestrator(source, TwoLeads(), Flat(), engineer, ctx, LOOP).run()
        requests = [e for e in events.events if e["kind"] == "request"]
        sent[per_machine] = [(e["t_h"], e["data"]["entity_id"]) for e in requests]
    assert sent[0] == [(1.0, "A"), (2.0, "B")]  # one engineer: the top lead a step
    assert sent[1] == [(1.0, "A"), (1.0, "B")]


def test_loop_tells_the_method_which_request_id_each_lead_got():
    class Told(Always):
        def sent(self, request: Request, request_id: int) -> None:
            self.told = (request.entity_id, request_id)

    method = Told()
    loop_on(FakeSource(2.0), method).run()
    assert method.told == ("C1", 1)


def test_orchestrator_uses_ranker_reroute_mitigation_and_direct_wet_clean():
    from event_checks import problems
    from test_contracts import PAYLOAD

    class RerouteRanker(Flat):
        def best_mitigation(self, now_h, r, inspect_h, wafer_usd, tool_hour_usd) -> str:
            return "reroute"

    class CleanAndInspect(Method):
        name = "clean_and_inspect"

        def set_ranker(self, ranker) -> None:
            self.ranker = ranker

        def step(self, now_h: float, rows: list[Row]) -> Decision:
            return Decision(
                [
                    Request("inspect", "etch_chamber", "C1", 0.9),
                    Request(
                        "wet_clean",
                        "etch_chamber",
                        "C2",
                        1.0,
                        3.0,
                        evidence={"hours": 6.0},
                    ),
                ]
            )

    source, events, method, ranker = (
        FakeSource(5.0),
        EventLog(),
        CleanAndInspect(),
        RerouteRanker(),
    )
    Orchestrator(
        source,
        method,
        ranker,
        Engineer({"inspect_delay_h": 2.0, "gauge_study_h": 4.0}),
        RunContext("a", None, events),
        LOOP,
    ).run()
    assert method.ranker is ranker
    kinds = [(a.kind, a.entity_id) for _, a in source.acts]
    assert ("reroute", "C1") in kinds and ("wet_clean", "C2") in kinds
    assert ("hold", "C1") not in kinds
    for e in events.events:
        assert PAYLOAD.get(e["kind"], set()) <= set(e["data"]), e
    assert problems(events.events) == []
