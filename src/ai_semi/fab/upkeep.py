"""Upkeep of the line: holds, inspections, requested metrology, cleans and repairs."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from ai_semi.config import keyed
from ai_semi.types import FAULT_FOUND, Action, Row

if TYPE_CHECKING:
    from ai_semi.fab.line import FabLine

HOURS_PER_DAY = 24.0


class Upkeep:
    """What happens to machines on a :class:`FabLine` besides running lots."""

    def __init__(self, line: FabLine) -> None:
        self.line = line
        self.inspections: list[dict[str, Any]] = []
        self.requests: list[tuple[float, int]] = []

    def maint(
        self, mid: str, kind: str, start: float, end: float, **extra: Any
    ) -> None:
        """Release a maintenance row for machine ``mid``."""
        m = self.line.layout.machines.get(mid)
        row = {"tool_id": m.tool_id if m else "", "chamber_id": mid, "kind": kind}
        row |= {"start_h": start, "end_h": end} | extra
        self.line.release([Row("maintenance", start, row)])

    def hold(self, action: Action) -> None:
        """Keep a machine out of routing until ``action.until_h``."""
        m = self.line.layout.machines.get(action.entity_id)
        if m is not None:
            m.held_until = max(m.held_until, action.until_h)
            self.maint(m.mid, "hold", self.line.t, action.until_h)

    def reroute(self, action: Action) -> None:
        """Keep a machine out of routing until ``until_h`` and re-dispatch its queue."""
        line = self.line
        m = line.layout.machines.get(action.entity_id)
        if m is not None and action.until_h > line.t:
            m.held_until = max(m.held_until, action.until_h)
            queued, m.queue = list(m.queue), []
            for lot, step, *_ in queued:
                line.push(line.t, "step", (lot, step))
            self.maint(m.mid, "reroute", line.t, action.until_h)

    def wet_clean(self, action: Action) -> None:
        """Start an unscheduled wet clean on an etch chamber if not already down."""
        line = self.line
        m = line.layout.machines.get(action.entity_id)
        if m is not None and m.kind == "etch" and m.down_until <= line.t:
            self.start_clean(m, line.t)

    def inspect(self, action: Action) -> None:
        """The engineer's verdict: repaired if the entity is an active culprit."""
        line, t = self.line, self.line.t
        event = line.plan.active_on(action.entity_type, action.entity_id, t)
        if event is not None:
            verdict = FAULT_FOUND
            self.end_fault(event, t, "engineer")
        elif action.entity_type in ("supplier", "product"):
            verdict = "real_difference_not_tool_fault"
        else:
            verdict = "no_fault_found"
        event_id = None if event is None else line.plan.events.index(event)
        record = {"request_id": action.request_id, "entity_type": action.entity_type}
        record |= {"entity_id": action.entity_id, "done_h": t, "verdict": verdict}
        self.inspections.append(record | {"event_id": event_id})
        extra = {"verdict": verdict, "request_id": action.request_id}
        self.maint(action.entity_id, "engineer_verdict", t, t, **extra)

    def metrology(self, uids: list[str]) -> None:
        """Extra depth readings of etched wafers, within the daily budget."""
        line, t = self.line, self.line.t
        obs = line.cfg["observe"]
        used = sum(n for when, n in self.requests if when > t - HOURS_PER_DAY)
        records = line.maker.records
        ok = [
            u
            for u in dict.fromkeys(uids)
            if records.get(u, {}).get("etch_end_h", math.inf) <= t
        ]
        ok = ok[: max(obs["request_budget_per_day"] - used, 0)]
        if ok:
            self.requests.append((t, len(ok)))
        for uid in ok:
            rng = keyed(line.seed, "request", uid, round(t, 6))
            delay = float(rng.uniform(*obs["metrology_delay_h"]))
            line.push(t + delay, "reading", ("etch_depth", uid, True))

    def on_onset(self, t: float, index: int) -> None:
        """A planned fault event starts."""
        self.line.plan.arm(index, t)

    def on_sort_repair(self, t: float, index: int) -> None:
        """The status quo: repair once sort shows a bad lot from the faulty machine
        (``LotFlow._sorted_lot``, plus a delay)."""
        event = self.line.plan.events[index]
        if event.end_h is None:
            self.end_fault(event, t, "sort")

    def end_fault(self, event: Any, t: float, by: str) -> None:
        """End a fault event, take its machine down for repair, arm the next event."""
        line = self.line
        nxt = line.plan.end(event, t, by)
        entity = event.culprit()[1]
        m = line.layout.machines.get(entity)
        if m is not None:
            repair_h = line.cfg["maintenance"]["repair_duration_h"]
            m.held_until = max(m.held_until, t + repair_h)
            self.maint(entity, "repair", t, m.held_until)
        if nxt is not None:
            line.push(t + line.plan.events[nxt].gap_h, "onset", nxt)

    def start_clean(self, m: Any, t: float) -> None:
        """Wet clean: the chamber is down, its post-clean shift may change."""
        line = self.line
        m.down_until = t + line.cfg["maintenance"]["wet_clean_duration_h"]
        self.maint(m.mid, "wet_clean", t, m.down_until)
        for p in line.benign:
            if (
                p.kind == "post_clean_shift"
                and p.machine == m.mid
                and p.end_h == math.inf
            ):
                p.end_h = t
        rng = keyed(line.seed, "post_clean", m.mid, m.cleans)
        line.benign += line.benign_plan.post_clean(rng, m.mid, m.down_until)
        self.clean_reset(m)

    def clean_reset(self, m: Any) -> None:
        """A chamber restarts its clean cycle: wafer count, dataset cursor, interval."""
        m.wafers_since_clean, m.cleans = 0, m.cleans + 1
        rng = keyed(self.line.seed, "clean", m.mid, m.cleans)
        m.cursor = self.line.pools.restart(rng)
        m.interval = self.line.policy.next_interval(rng)
