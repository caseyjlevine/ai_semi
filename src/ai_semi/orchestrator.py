"""The loop: advance the source, hand new rows to the method, rank, act."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from typing import Any

from ai_semi.context import RunContext
from ai_semi.engineer import MACHINE_TYPES, Engineer
from ai_semi.interfaces import Method, Ranker, Source
from ai_semi.saves import DAY_H
from ai_semi.types import FAULT_FOUND, SOURCES, Action, Request, Row

MITIGATION_KINDS = ("reroute", "wet_clean")


def lead_fields(r: Request, hold: bool) -> dict[str, Any]:
    """The lead fields a ``leads`` item and a ``request`` event carry."""
    fields = {
        "entity_type": r.entity_type,
        "entity_id": r.entity_id,
        "p_real": r.p_real,
    }
    fields |= {"wafers_at_risk": r.wafers_at_risk, "hold": hold}
    fields |= {"stream": r.evidence["stream"]} if "stream" in r.evidence else {}
    fields |= {"model": True} if r.evidence.get("model") else {}
    return fields | {"claim_id": r.evidence.get("claim_id")}


def _marks(maint: list[Row]) -> list[dict[str, Any]]:
    return [
        {
            "entity_id": r.values["chamber_id"],
            "kind": r.values["kind"],
            "t_h": r.known_at_h,
        }
        for r in maint
    ]


def _mitigation(loop: Orchestrator, r: Request, now: float) -> str:
    """Protective mitigation during inspection: ``none``, ``hold`` or ``reroute``."""
    if r.entity_type not in MACHINE_TYPES:
        return "none"
    if hasattr(loop.ranker, "best_mitigation"):
        cfg = loop.cfg
        return loop.ranker.best_mitigation(
            now,
            r,
            cfg["inspect_window_h"],
            cfg["wafer_cost_usd"],
            cfg["tool_hour_cost_usd"],
        )
    return "hold" if loop._hold(r) else "none"


def _direct_action(loop: Orchestrator, r: Request, now: float, req_id: int) -> None:
    """Execute a standalone ``reroute`` or ``wet_clean`` request and log its action."""
    default_h = 6.0 if r.kind == "wet_clean" else loop.cfg["inspect_window_h"]
    until = now + float(r.evidence.get("hours", default_h))
    act = Action(
        r.kind, r.entity_type, r.entity_id, at_h=now, until_h=until, request_id=req_id
    )
    loop.source.act(act)
    loop.log(
        "action",
        request_id=req_id,
        kind=act.kind,
        entity_type=act.entity_type,
        entity_id=act.entity_id,
        until_h=until,
    )


def _pack_state(loop: Orchestrator) -> dict[str, Any]:
    eng = loop.engineer
    busy = None if eng is None else {k: list(v) for k, v in eng.busy.items()}
    work = None if eng is None else (busy, list(eng.queue))
    return {
        "request_id": loop.request_id,
        "sent": dict(loop.sent),
        "blocked_until": dict(loop.blocked_until),
        "inspected": dict(loop.inspected),
        "engineer": work,
        "carry": list(loop.carry),
    }


def _unpack_state(loop: Orchestrator, state: dict[str, Any]) -> None:
    loop.request_id, loop.sent = state["request_id"], dict(state["sent"])
    loop.blocked_until = dict(state["blocked_until"])
    loop.inspected = dict(state["inspected"])
    loop.carry = list(state.get("carry", []))  # none in saves before Nov 25
    loop.last_ranked = list(state.get("last_ranked", []))  # in day saves only
    if loop.engineer is not None and state["engineer"] is not None:
        busy, queue = state["engineer"]
        loop.engineer.busy = {k: list(v) for k, v in busy.items()}
        loop.engineer.queue = list(queue)


def _log_leads(loop: Orchestrator, top: list[Request], now: float) -> None:
    summary = [(r.entity_id, round(r.p_real, 4)) for r in top]
    if summary != loop.last_ranked:
        loop.last_ranked = summary
        items = [
            {"rank": i + 1} | lead_fields(r, _mitigation(loop, r, now) != "none")
            for i, r in enumerate(top)
        ]
        loop.log("leads", ranked=items)


class Orchestrator:
    """One arm of a run: due actions, source advance, method step, ranker, engineer."""

    name = "orchestrator"

    def __init__(
        self,
        source: Source,
        method: Method,
        ranker: Ranker,
        engineer: Engineer | None,
        ctx: RunContext,
        cfg: dict[str, Any],
        mask: Any = None,
    ) -> None:
        self.source, self.method = source, method
        self.ranker, self.engineer = ranker, engineer
        self.ctx, self.cfg, self.mask = ctx, cfg, mask
        for plugin in (source, method, ranker, engineer):
            if plugin is not None:
                plugin.bind(ctx)
        if hasattr(method, "set_ranker"):
            method.set_ranker(ranker)
        if hasattr(method, "set_free"):  # a lead waits while its entity cools down
            method.set_free(self._free)
        self.request_id = 0
        self.sent: dict[str, float] = {}
        self.inspected: dict[str, str] = {}
        self.blocked_until: dict[str, float] = {}
        self.last_ranked: list = []
        self.carry: list[Row] = []  # released while the method thought

    def log(self, kind: str, /, **data: Any) -> None:
        self.ctx.log(self.name, kind, **data)

    def run(
        self, on_day: Callable[[float], bool] | None = None, resumed: bool = False
    ) -> bool:
        """Run to the source's horizon, calling ``on_day`` (a day save) each time the
        clock passes a fab day; it returns True to stop there.

        Args:
            on_day: Called with the hour, h, after a step that passed a day.
            resumed: Carries on from a day save, whose start is logged already.

        Returns:
            Whether it stopped before the horizon.
        """
        src = self.source
        self.ctx.now_h = src.now_h()
        if not resumed:
            self.log("start", entities=src.entities(), sources=list(SOURCES))
            checker = getattr(self.method, "checker", None)
            if checker is not None:
                checker.relog(self.method.log)
        day, stopped = math.floor(self.ctx.now_h / DAY_H), False
        while src.now_h() < src.horizon_h - 1e-9:
            now = self._clock()
            self._due(now)
            target = now + self.cfg["step_h"]
            if self.engineer and now < self.engineer.next_due_h() < target:
                target = self.engineer.next_due_h()
            rows = self.carry + self._take(src.advance(target - now))
            now = self._clock()
            decision = self.method.step(now, rows)
            self.carry, end = [], now + decision.think_s / 3600.0
            while not src.realtime and now < min(end, src.horizon_h) - 1e-9:
                due = self.engineer.next_due_h() if self.engineer else math.inf
                self.carry += self._take(src.advance(max(min(end, due) - now, 0.0)))
                now = self._clock()
                self._due(now)
            self._act(now, decision.requests, rows)
            if on_day and math.floor(now / DAY_H) > day and now < src.horizon_h - 1e-9:
                day = math.floor(now / DAY_H)
                if on_day(now):
                    stopped = True
                    break
        if hasattr(self.method, "close"):
            self.method.close()
        return stopped

    def state(self) -> dict[str, Any]:
        """Carried request ids, cool-downs, engineer queue and carried rows."""
        return _pack_state(self)

    def load(self, state: dict[str, Any]) -> None:
        """Carry on from :meth:`state` of the run this one continues."""
        _unpack_state(self, state)

    def _due(self, now: float) -> None:
        for action in self.engineer.due(now) if self.engineer else []:
            self.source.act(action)
            self.log(
                "action",
                request_id=action.request_id,
                kind=action.kind,
                entity_type=action.entity_type,
                entity_id=action.entity_id,
                until_h=action.until_h,
            )

    def _clock(self) -> float:
        self.ctx.now_h = self.source.now_h()
        return self.ctx.now_h

    def _take(self, rows: list[Row]) -> list[Row]:
        maint = [r for r in rows if r.source == "maintenance"]
        self.log(
            "step",
            rows=dict(Counter(r.source for r in rows)),
            maintenance=_marks(maint),
        )
        for r in maint:
            if r.values["kind"] == "engineer_verdict":
                self._verdict(r)
        self.ctx.rows(rows)
        return self.mask.apply(rows) if self.mask else rows

    def _verdict(self, row: Row) -> None:
        v = row.values
        entity, verdict = v["chamber_id"], v["verdict"]
        kind = self.inspected.get(entity, "")
        ids = {"request_id": v["request_id"], "entity_type": kind, "entity_id": entity}
        self.log("verdict", **ids, verdict=verdict)
        if verdict != FAULT_FOUND:
            until = row.known_at_h + self.cfg["false_lead_cooldown_h"]
            self.blocked_until[entity] = max(
                self.blocked_until.get(entity, -math.inf), until
            )

    def _act(self, now: float, requests: list[Request], rows: list[Row]) -> None:
        for r in requests:
            if r.kind == "metrology":
                self._send(r, now, "none")
        inspect = [r for r in requests if r.kind == "inspect"]
        ranked = self.ranker.rank(now, inspect, rows)
        top = ranked[: self.cfg["top_k"]]
        _log_leads(self, top, now)
        each = self.engineer is not None and self.engineer.per_machine > 0
        for lead in ranked if each else top:
            if self._free(lead.entity_id, now):
                self._send(lead, now, _mitigation(self, lead, now))
                if not each:
                    break
        direct = [r for r in requests if r.kind in MITIGATION_KINDS]
        if hasattr(self.ranker, "protective_requests") and self.ctx.arm != "status_quo":
            direct += self.ranker.protective_requests(
                now,
                self.blocked_until,
                self.cfg["wafer_cost_usd"],
                self.cfg["tool_hour_cost_usd"],
            )
        for r in direct:
            key = f"{r.kind}:{r.entity_id}"
            if now - self.sent.get(key, -math.inf) >= self.cfg["recommend_cooldown_h"]:
                self._send(r, now, "reroute" if r.kind == "reroute" else "none")

    def _send(self, r: Request, now: float, mitigation: bool | str) -> None:
        mit = (
            mitigation
            if isinstance(mitigation, str)
            else ("hold" if mitigation else "none")
        )
        self.request_id += 1
        resent = r.kind == "inspect" and r.entity_id in self.sent
        extra = {"monitor_id": r.evidence.get("monitor_id"), "resent": resent}
        data = (
            {"request_id": self.request_id, "kind": r.kind}
            | lead_fields(r, mit != "none")
            | extra
        )
        self.log("request", **data, **({"uids": r.uids[:20]} if r.uids else {}))
        self.method.sent(r, self.request_id)
        base = {"at_h": now, "request_id": self.request_id}
        if r.kind == "metrology":
            self.source.act(Action("metrology", uids=list(r.uids), **base))
            return
        if r.kind in MITIGATION_KINDS:
            self.sent[f"{r.kind}:{r.entity_id}"] = now
            _direct_action(self, r, now, self.request_id)
            return
        self.sent[r.entity_id], self.inspected[r.entity_id] = now, r.entity_type
        if self.engineer is not None:
            self.engineer.submit(r, mit, self.request_id, now)
        else:
            self.source.act(Action(r.kind, r.entity_type, r.entity_id, **base))

    def _free(self, entity: str, now: float) -> bool:
        last = self.sent.get(entity, -math.inf)
        recent = now - last < self.cfg["recommend_cooldown_h"]
        return not recent and now >= self.blocked_until.get(entity, -math.inf)

    def _hold(self, r: Request) -> bool:
        cfg = self.cfg
        loss_usd = r.p_real * r.wafers_at_risk * cfg["wafer_cost_usd"]
        idle_usd = cfg["inspect_window_h"] * cfg["tool_hour_cost_usd"]
        return r.entity_type in MACHINE_TYPES and loss_usd >= idle_usd
