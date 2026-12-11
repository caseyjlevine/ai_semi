"""FabLine: dataset rows put on machines along a lot timeline, with perturbations.

There is no physics and there are no queues. A lot moves dep -> litho -> etch with fixed
transfer times; at each step it gets one free machine from fixed weights (held or
cleaning machines are skipped). Holds, repairs and cleans take effect at lot
boundaries. Rows carry ``known_at_h`` and are released only once that time passes.
"""

from __future__ import annotations

import heapq
import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from ai_semi.config import keyed
from ai_semi.fab.faults import FaultPlan
from ai_semi.fab.flow import LotFlow
from ai_semi.fab.layout import Layout, Pools
from ai_semi.fab.plans import BenignPlan
from ai_semi.fab.traces import flush_traces
from ai_semi.fab.upkeep import Upkeep
from ai_semi.fab.wafers import WaferMaker
from ai_semi.interfaces import MaintenancePolicy, Source
from ai_semi.types import Action, Row, Table


class _Pickler(pickle.Pickler):
    """Pickles a line without its dataset pools (rebuilt from the tables on resume)."""

    def __init__(self, file: Any, pools: Pools) -> None:
        super().__init__(file)
        self.pools = pools

    def persistent_id(self, obj: Any) -> str | None:
        return "pools" if obj is self.pools else None


class _Unpickler(pickle.Unpickler):
    def __init__(self, file: Any, pools: Pools) -> None:
        super().__init__(file)
        self.pools = pools

    def persistent_load(self, pid: str) -> Pools:
        return self.pools


def _finish_line(line: FabLine, folder: str) -> dict[str, Any]:
    """Write ``truth.json``, ``wafers.parquet`` and ``state.pkl`` at a segment end."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    wafers = [
        w
        for w in line.maker.records.values()
        if w.get("etch_end_h", line._horizon + 1.0) <= line._horizon
    ]
    events = line.plan.truth(line._horizon)
    truth = {
        "segments": line.segments,
        "horizon_h": line._horizon,
        "events": events,
        "inspections": line.upkeep.inspections,
        "entities": line.entities(),
    }
    (out / "truth.json").write_text(json.dumps(truth, allow_nan=False, default=str))
    frame = pd.DataFrame(
        [w | {"event_ids": json.dumps(w["event_ids"])} for w in wafers]
    )
    frame.to_parquet(out / "wafers.parquet")
    with (out / "state.pkl").open("xb") as handle:
        _Pickler(handle, line.pools).dump(line)
    return {"horizon_h": line._horizon, "events": len(events), "wafers": len(wafers)}


class FabLine(Source):
    """The simulated line as a data source (holds the sealed fault plan).

    Args:
        cfg: ``configs/fab.toml`` (with overrides).
        tables: Adapter tables by name; ``[pools.roles]`` picks the line's roles.
        seed: First segment's seed; also keys the layout and the lot stream.
        scenario: First segment's fault type, or "none".
        maintenance: When chambers are cleaned.
        days: First segment's length, days (default ``episode.days``).
    """

    name = "fab"

    def __init__(
        self,
        cfg: dict,
        tables: dict[str, Table],
        seed: int,
        scenario: str,
        maintenance: MaintenancePolicy,
        days: float | None = None,
        trace_dir: str | None = None,
    ) -> None:
        self.cfg, self.seed, self.policy = cfg, int(seed), maintenance
        self.trace_dir = trace_dir
        self._pending_traces: list[tuple[float, int, dict[str, Any], Any]] = []
        self.pools = Pools(tables, cfg["pools"])
        self.layout = Layout(cfg["layout"], keyed(seed, "layout"))
        self.facts = self.layout.facts(self.pools.sensors, sorted(cfg["products"]))
        off_target = self.pools.cd_mean_nm - cfg["spec"]["cd_target_nm"]
        self.facts |= {"cd_sd_nm": self.pools.cd_sd_nm, "cd_off_target_nm": off_target}
        self.plan = FaultPlan(self.facts, cfg["faults"])
        self.benign_plan = BenignPlan(cfg["benign"], self.facts)
        self.benign = self.benign_plan.drift(keyed(seed, "drift"))
        self.maker = WaferMaker(cfg, self.pools, self.seed)
        self.t, self.heap, self.pending, self.seq = 0.0, [], [], 0
        self.segments: list[dict[str, Any]] = []
        self.flow, self.upkeep = LotFlow(self), Upkeep(self)
        self.handlers = {
            "lot": self.flow.on_lot,
            "step": self.flow.on_step,
            "wafer": self.flow.on_wafer,
            "reading": self.flow.on_reading,
            "onset": self.upkeep.on_onset,
            "sort_repair": self.upkeep.on_sort_repair,
        }
        for chamber in self.layout.chambers:
            self.upkeep.clean_reset(self.layout.machines[chamber])
        self._horizon = 0.0
        days = days or cfg["episode"]["days"]
        self.extend({"days": days, "seed": seed, "scenario": scenario})
        self.push(self.flow.arrival(0.0), "lot", None)

    @classmethod
    def resume(
        cls,
        state: str,
        cfg: dict,
        tables: dict[str, Table],
        seed: int,
        scenario: str,
        maintenance: MaintenancePolicy,
        days: float | None = None,
        extend: bool = True,
        trace_dir: str | None = None,
    ) -> FabLine:
        """A finished line carried on for one more segment (continued runs), or a
        day save's line carried on where it was (``extend`` False).

        Args:
            state: The earlier run's ``state.pkl`` (written by :meth:`finish`), or a
                day save's line (:meth:`save`).
            cfg, tables, seed, scenario, maintenance, days: As for the constructor;
                the segment's settings and the dataset pools are this run's.
            extend: Add the next segment (False: the save's segment goes on).
            trace_dir: Optional directory for append-only binary wafer traces.
        """
        with open(state, "rb") as handle:
            line = _Unpickler(handle, Pools(tables, cfg["pools"])).load()
        line.cfg = line.maker.cfg = cfg
        line.policy = maintenance
        line.trace_dir = trace_dir
        if not hasattr(line, "_pending_traces"):
            line._pending_traces = []
        days = days or cfg["episode"]["days"]
        if extend:
            line.extend({"days": days, "seed": seed, "scenario": scenario})
        return line

    def save(self, path: str) -> None:
        """Pickle the line as it is now, mid-segment (an arm's day save)."""
        with open(path, "xb") as handle:
            _Pickler(handle, self.pools).dump(self)

    def now_h(self) -> float:
        return self.t

    @property
    def horizon_h(self) -> float:
        return self._horizon

    def entities(self) -> list[dict[str, Any]]:
        lay = self.layout
        out = [{"id": d, "kind": "dep_tool", "sister": None} for d in lay.dep_tools]
        out += [{"id": s, "kind": "scanner", "sister": None} for s in lay.scanners]
        for c in lay.chambers:
            out.append({"id": c, "kind": "etch_chamber", "sister": lay.sisters[c][0]})
        return out + [{"id": g, "kind": "gauge", "sister": None} for g in lay.gauges]

    def advance(self, dt_h: float) -> list[Row]:
        target = min(self.t + max(dt_h, 0.0), self._horizon)
        while self.heap and self.heap[0][0] < target:
            t, _, kind, payload = heapq.heappop(self.heap)
            self.t = max(self.t, t)
            self.handlers[kind](t, payload)
        self.t = max(self.t, target)
        out, due_traces = [], []
        while self._pending_traces and self._pending_traces[0][0] <= self.t:
            _, _, meta, arr = heapq.heappop(self._pending_traces)
            due_traces.append((meta, arr))
        if due_traces and self.trace_dir:
            flush_traces(self.trace_dir, due_traces)
        while self.pending and self.pending[0][0] <= self.t:
            out.append(heapq.heappop(self.pending)[2])
        return out

    def act(self, action: Action) -> None:
        if action.kind == "hold":
            self.upkeep.hold(action)
        elif action.kind == "reroute":
            self.upkeep.reroute(action)
        elif action.kind == "wet_clean":
            self.upkeep.wet_clean(action)
        elif action.kind == "inspect":
            self.upkeep.inspect(action)
        elif action.kind == "metrology":
            self.upkeep.metrology(action.uids)
        else:
            raise ValueError(f"unknown action kind {action.kind!r}")

    def extend(self, segment: dict[str, Any]) -> float:
        if self.t < self._horizon - 1e-9:
            end = self._horizon
            raise ValueError(
                f"extend only at a segment end: now {self.t} h, end {end} h"
            )
        start, seed = self._horizon, int(segment["seed"])
        span = float(segment["days"]) * 24.0
        frac = keyed(seed, "segment", start).uniform(
            *self.cfg["episode"]["mix_switch_frac"]
        )
        switch = start + float(frac) * span
        scenario = segment["scenario"]
        self.segments.append(
            {
                "k": len(self.segments),
                "start_h": start,
                "end_h": start + span,
                "switch_h": switch,
                "seed": seed,
                "scenario": scenario,
            }
        )
        self.benign += self.benign_plan.segment(
            keyed(seed, "benign", start), start, span
        )
        rng = keyed(seed, "fault", start)
        first = self.plan.plan_segment(scenario, rng, start, span, switch)
        if first is not None:
            self.push(self.plan.events[first].planned_h, "onset", first)
        self._horizon = start + span
        return self._horizon

    def finish(self, folder: str) -> dict[str, Any]:
        return _finish_line(self, folder)

    def push(self, t: float, kind: str, payload: Any) -> None:
        """Schedule a line event (lot, step, reading, onset, sort_repair) at ``t``."""
        self.seq += 1
        heapq.heappush(self.heap, (t, self.seq, kind, payload))

    def release(self, rows: list[Row]) -> None:
        """Hold rows (and any newly etched wafer traces) until their ``known_at_h``."""
        for t_h, meta, trace in getattr(self.maker, "pending_traces", ()):
            self.seq += 1
            heapq.heappush(self._pending_traces, (t_h, self.seq, meta, trace))
        if hasattr(self.maker, "pending_traces"):
            self.maker.pending_traces.clear()
        for row in rows:
            self.seq += 1
            heapq.heappush(self.pending, (row.known_at_h, self.seq, row))

    def segment_at(self, t: float) -> dict[str, Any]:
        """The segment running at ``t``."""
        return max(
            (s for s in self.segments if s["start_h"] <= t), key=lambda s: s["start_h"]
        )
