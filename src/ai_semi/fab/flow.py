"""Lots through the line: arrivals, routing at each step, wafer rows and readings."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from ai_semi.config import keyed
from ai_semi.types import Row

if TYPE_CHECKING:
    from ai_semi.fab.line import FabLine

STEPS = ("dep", "litho", "etch")
SERIAL = ("litho", "etch")  # one wafer at a time; dep tools are often multi-station
READING_KIND = {"litho": "adi_cd", "etch": "etch_depth"}
SORTED_ON = (
    ("etch_chamber", "chamber", "etch_end_h"),
    ("scanner", "scanner", "litho_end_h"),
)


def p_chart_limit(p: float, n: int) -> float:
    """3-sigma upper limit of a p chart, fraction: lots of ``n`` wafers failing at
    share ``p`` (course Module 6 SPC notebook, p chart of lot probe yield)."""
    return p + 3.0 * math.sqrt(p * (1.0 - p) / n)


class LotFlow:
    """Moves lots dep -> litho -> etch on a :class:`FabLine` (its event handlers)."""

    def __init__(self, line: FabLine) -> None:
        self.line = line
        self.n_lots = 0

    def arrival(self, t: float) -> float:
        """Next lot start after ``t`` (Poisson), hours."""
        rate = self.line.cfg["timeline"]["lot_starts_per_day"] / 24.0
        gap = keyed(self.line.seed, "arrival", self.n_lots).exponential(1.0 / rate)
        return t + float(gap)

    def on_lot(self, t: float, _: Any) -> None:
        """Start a lot: product (or its new variant) and supplier from the mix."""
        line, cfg = self.line, self.line.cfg
        line.push(self.arrival(t), "lot", None)
        self.n_lots += 1
        rng = keyed(line.seed, "lot", self.n_lots)
        mix = cfg["mix"]["before" if t < line.segment_at(t)["switch_h"] else "after"]
        names, share = zip(*sorted(mix["products"].items()), strict=True)
        physics = str(rng.choice(names, p=share))
        names, share = zip(*sorted(mix["suppliers"].items()), strict=True)
        supplier = str(rng.choice(names, p=share))
        label = physics
        for p in line.benign:
            variant = p.kind == "new_product" and p.product.startswith(physics)
            if variant and t >= p.start_h:
                label = (
                    p.product
                    if rng.random() < cfg["benign"]["new_product_share"]
                    else label
                )
        lot_id = f"L{self.n_lots:05d}"
        lot = {
            "lot_id": lot_id,
            "index": self.n_lots,
            "product": label,
            "physics": physics,
        }
        lot |= {"supplier": supplier, "dep": ""}
        line.release([Row("lot_history", t, self._history(lot, "start", None, t, t))])
        line.push(t, "step", (lot, "dep"))

    @staticmethod
    def _history(
        lot: dict, step: str, machine: Any, t_in: float, t_out: float, wait: float = 0.0
    ) -> dict:
        tool, chamber = (machine.tool_id, machine.mid) if machine else ("", "")
        return {
            "lot_id": lot["lot_id"],
            "step": step,
            "tool_id": tool,
            "chamber_id": chamber,
            "product": lot["product"],
            "supplier": lot["supplier"],
            "track_in_h": t_in,
            "move_out_h": t_out,
            "queue_wait_h": wait,  # for a busy single-wafer machine
        }

    def on_step(self, t: float, payload: tuple[dict, str]) -> None:
        """Send the lot to one free machine of the step; a busy single-wafer machine
        queues it until the lot before it is done. Its wafers run one at a time."""
        line, (lot, step) = self.line, payload
        machines = line.layout.machines
        ids, weights = line.layout.candidates(step, lot["dep"])
        free = [
            (i, w) for i, w in zip(ids, weights, strict=True) if machines[i].free(t)
        ]
        if not free:
            later = min(
                max(machines[i].held_until, machines[i].down_until) for i in ids
            )
            return line.push(later, "step", payload)
        ids, weights = zip(*free, strict=True)
        rng = keyed(line.seed, "route", step, lot["index"])
        m = machines[
            ids[int(rng.choice(len(ids), p=[w / sum(weights) for w in weights]))]
        ]
        lot[step], first = m.mid, (lot, step, m.mid, 1, t, t)
        if step in SERIAL and m.lot is not None:  # busy: wait its turn
            return m.queue.append(first)
        if step in SERIAL:
            m.lot = lot["lot_id"]
        line.push(max(t, m.busy_until), "wafer", first)  # after a wafer in process

    def on_wafer(self, t: float, payload: tuple) -> None:
        """Start the lot's next wafer at ``t`` (h) if its machine is free (a hold,
        repair or clean stops every wafer not yet started until the machine is back)."""
        line, (lot, step, mid, slot, arrived_h, start_h) = self.line, payload
        m, maker = line.layout.machines[mid], line.maker
        if not m.free(t):
            return line.push(max(m.held_until, m.down_until), "wafer", payload)
        faults, start_h = line.plan.perturbations(), t if slot == 1 else start_h
        uid, wt = f"{lot['lot_id']}.{slot}", t + 1.0 / m.wph
        if step in SERIAL:
            m.busy_until = wt
        if step == "dep":
            rows = maker.dep(m, lot, uid, wt, faults, line.layout.gauges)
        elif step == "litho":
            rows = maker.litho(m, lot, uid, wt, faults, line.plan)
        else:
            s_fn = lambda p: (  # noqa: E731
                line.seed if p.start_h <= 0.0 else line.segment_at(p.start_h)["seed"]
            )
            rows = maker.etch(
                m, lot, uid, slot, wt, line.benign, faults, line.plan, s_fn
            )
            m.wafers_since_clean += 1
            self._touched(uid)
            if slot == line.cfg["timeline"]["wafers_per_lot"]:
                self._sorted_lot(lot)
        self._schedule_reading(step, uid, slot, wt)
        if slot < line.cfg["timeline"]["wafers_per_lot"]:
            line.release(rows)
            return line.push(wt, "wafer", (*payload[:3], slot + 1, arrived_h, start_h))
        history = self._history(lot, step, m, start_h, wt, start_h - arrived_h)
        line.release(rows + [Row("lot_history", wt, history)])
        if step in SERIAL:  # the machine passes to the next lot in its queue
            nxt = m.queue.pop(0) if m.queue else None
            m.lot = nxt[0]["lot_id"] if nxt else None
            if nxt:
                line.push(wt, "wafer", nxt)
        if step == "etch" and line.policy.due(m, wt):
            line.upkeep.start_clean(m, wt)
        if step != "etch":
            nxt = STEPS[STEPS.index(step) + 1]
            line.push(wt + line.cfg["timeline"]["transfer_h"], "step", (lot, nxt))

    def _schedule_reading(self, step: str, uid: str, slot: int, end_h: float) -> None:
        """Routine sampling: the configured wafer slots get a reading after a delay."""
        obs = self.line.cfg["observe"]
        if step in READING_KIND and slot in obs["metrology_slots"]:
            kind = READING_KIND[step]
            rng = keyed(self.line.seed, "met_delay", uid, kind)
            delay = float(rng.uniform(*obs["metrology_delay_h"]))
            self.line.push(end_h + delay, "reading", (kind, uid, False))

    def _touched(self, uid: str) -> None:
        """Record which fault events changed this wafer."""
        line = self.line
        rec = line.maker.records[uid]
        for i in dict.fromkeys(rec["event_ids"]):
            event = line.plan.events[i]
            t = (
                rec["litho_end_h"]
                if event.kind == "scanner_drift"
                else rec["etch_end_h"]
            )
            line.plan.touched(event, t, rec["sort_h"])

    def _sorted_lot(self, lot: dict) -> None:
        """Waiting for sort: once its last wafer is sorted, a lot
        whose failed wafers, of any cause, cross the p chart's limit has the status quo
        repair each fault it ran under on its etch chamber or scanner, after a delay."""
        line, n = self.line, self.line.cfg["timeline"]["wafers_per_lot"]
        maint = line.cfg["maintenance"]
        recs = [line.maker.records[f"{lot['lot_id']}.{k}"] for k in range(1, n + 1)]
        failed = sum(not r["passed"] for r in recs)
        if failed <= p_chart_limit(maint["sort_repair_fail_share"], n) * n:
            return
        shown_h = max(r["sort_h"] for r in recs) + maint["status_quo_repair_delay_h"]
        faults = [
            line.plan.active_on(entity_type, r[machine], r[when])
            for r in recs
            for entity_type, machine, when in SORTED_ON
        ]
        events = line.plan.events
        for i in dict.fromkeys(events.index(f) for f in faults if f is not None):
            line.push(shown_h, "sort_repair", i)

    def on_reading(self, t: float, payload: tuple[str, str, bool]) -> None:
        """A gauge reads a wafer (gauge faults apply at reading time)."""
        kind, uid, requested = payload
        line = self.line
        faults = [p for p in line.plan.perturbations() if p.step == "metrology"]
        gauges = line.layout.gauges
        row = line.maker.reading(kind, uid, t, gauges, faults, line.plan, requested)
        line.release([row])
