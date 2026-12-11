"""The sealed fault plan: seeded event chains, one per segment (never imported by
method or agent code; required test d).

A chain never overlaps itself: each event starts a drawn gap after the previous one
is repaired. ``recur`` repeats the latest first-type event on the same machine (or a
sister chamber). After the mix switch, first-type events favour named types not yet
seen in the segment.

Sizes: ``size_nm`` is where the faulty tool's CD centres, signed, from the
CD target; ``shift_nm`` is the move that puts it there from the data's mean (the zero
of ``y``). A gauge fault reads off by ``size_nm``. Post-wet-clean defects have no size
in nm; ``p0`` is their pattern's chance on the first wafer after the clean.
"""

from __future__ import annotations

from typing import Any

from ai_semi.fab.plans import FAULT_TYPES, FaultEvent, Perturbation

# The stream each fault type perturbs, the machine key in its params, its ramp time.
STREAM = {
    "single_bad_chamber": ("etch", "chamber", "chamber_ramp_h"),
    "confounded_tool_pair": ("etch", "chamber", "chamber_ramp_h"),
    "post_wet_clean_defects": ("etch", "chamber", "chamber_ramp_h"),
    "scanner_drift": ("litho", "scanner", "scanner_ramp_h"),
    "gauge_offset": ("metrology", "gauge", "gauge_ramp_h"),
    "gauge_drift": ("metrology", "gauge", "gauge_ramp_h"),
}


def perturbation_of(
    kind: str, p: dict, cfg: dict, t_h: float, cd_sd_nm: float
) -> Perturbation:
    """The perturbation a fault event puts on its stream from ``t_h``: the CD (or a
    gauge's reading) moves ``shift_nm``, and two sensors ``sensor_share`` of their SDs
    per measured CD SD (``cd_sd_nm``, nm) of that move."""
    step, key, ramp = STREAM[kind]
    if kind == "post_wet_clean_defects":
        fade = {"pattern": p["pattern"], "p0": p["p0"], "fade_wafers": p["fade"]}
        return Perturbation(
            kind, step, p[key], {}, t_h, shape="fade", fault=True, **fade
        )
    share = cfg["sensor_share"]
    if kind == "confounded_tool_pair":
        share *= cfg["confounded_sensor_share"]
    shift = p["shift_nm"]
    sensors = share * abs(shift) / cd_sd_nm
    cols = {
        "etch": {"y": shift} | {s: sensors for s in p["sensors"]},
        "litho": {"cd": shift},
        "metrology": {"reading": shift},
    }[step]
    shape = "ramp" if p.get("mode") == "ramp" or kind == "gauge_drift" else "offset"
    return Perturbation(
        kind, step, p[key], cols, t_h, shape=shape, ramp_h=cfg[ramp], fault=True
    )


class FaultPlan:
    """Seeded fault events and the perturbations they put on machine streams.

    Args:
        layout: Machine lists (chambers, sisters, dep_tools, preferred, scanners,
            gauges, sensors).
        cfg: The ``[faults]`` config section.
    """

    def __init__(self, layout: dict[str, Any], cfg: dict[str, Any]) -> None:
        self.layout, self.cfg = layout, cfg
        self.events: list[FaultEvent] = []

    def plan_segment(
        self, scenario: str, rng, start_h: float, span_h: float, switch_h: float
    ) -> int | None:
        """Draw one segment's chain; return the index of its first event (or None)."""
        if scenario == "none":
            return None
        if scenario not in FAULT_TYPES:
            raise ValueError(
                f"unknown scenario {scenario!r}; known: {FAULT_TYPES} or 'none'"
            )
        segment = max([e.segment for e in self.events], default=-1) + 1
        t = start_h + float(rng.uniform(*self.cfg["first_onset_frac"])) * span_h
        first, latest, seen = len(self.events), None, set()
        for i, plan_kind in enumerate(self.cfg["plan"]):
            gap = float(rng.uniform(*self.cfg["gap_after_repair_h"]))
            if i:
                t += self.cfg["nominal_event_duration_h"] + gap
            if t >= start_h + span_h:
                break
            size = float(rng.uniform(*self.cfg["size_nm"]))
            if plan_kind == "recur" and latest is not None:
                kind, previous = latest.kind, latest.params
            else:
                kind, previous, plan_kind = (
                    self._first_type(i, t, switch_h, rng, seen, scenario),
                    None,
                    "first",
                )
            event = FaultEvent(
                kind,
                self._params(kind, rng, size, previous),
                plan_kind,
                segment,
                t,
                gap,
            )
            latest = event if plan_kind == "first" else latest
            seen.update([kind] if t < switch_h else [])
            self.events.append(event)
        return first if len(self.events) > first else None

    def _first_type(
        self, i: int, t: float, switch_h: float, rng, seen: set, scenario: str
    ) -> str:
        if i == 0 or t < switch_h:
            return scenario
        named = self.cfg["named_types"]
        unseen, known = (
            [k for k in named if k not in seen],
            [k for k in named if k in seen],
        )
        if unseen and known and rng.random() >= self.cfg["post_switch_unseen_share"]:
            unseen = known
        return str(rng.choice(unseen or known))

    def _pick(self, rng, key: str, previous: dict | None) -> str:
        pool = {"chamber": "chambers", "scanner": "scanners", "gauge": "gauges"}[key]
        if previous is None:
            return str(rng.choice(self.layout[pool]))
        if key != "chamber" or rng.random() < self.cfg["recur_same_chamber_prob"]:
            return previous[key]
        return str(rng.choice(self.layout["sisters"][previous[key]]))

    def _params(self, kind: str, rng, size: float, previous: dict | None) -> dict:
        """Targets, size (``size`` nm, unsigned) and options of one event (a repeat
        keeps its target)."""
        p: dict[str, Any] = {"sign": int(rng.choice([-1, 1]))}
        p["size_nm"] = p["sign"] * size
        gauge = STREAM[kind][0] == "metrology"  # reads off by the size, no centre
        p["shift_nm"] = p["size_nm"] - (
            0.0 if gauge else self.layout["cd_off_target_nm"]
        )
        p["sensors"] = [
            str(s) for s in rng.choice(self.layout["sensors"], 2, replace=False)
        ]
        if kind == "single_bad_chamber":
            p.update(
                chamber=self._pick(rng, "chamber", previous),
                mode=str(rng.choice(["offset", "ramp"])),
            )
        elif kind == "confounded_tool_pair":
            dep = (
                previous["dep_tool"]
                if previous
                else str(rng.choice(self.layout["dep_tools"]))
            )
            chamber = (
                self.layout["preferred"][dep]
                if previous is None
                else self._pick(rng, "chamber", previous)
            )
            p.update(dep_tool=dep, chamber=chamber)
        elif kind == "post_wet_clean_defects":
            pattern = (
                previous["pattern"]
                if previous
                else str(rng.choice(self.cfg["defect_patterns"]))
            )
            p.update(chamber=self._pick(rng, "chamber", previous), pattern=pattern)
            p.update(
                fade=float(rng.uniform(*self.cfg["defect_fade_wafers"])),
                p0=float(rng.uniform(*self.cfg["defect_p0"])),
                size_nm=None,
                shift_nm=None,
            )
        elif kind == "scanner_drift":
            p.update(
                scanner=self._pick(rng, "scanner", previous),
                mode=str(rng.choice(["offset", "ramp"])),
            )
        else:
            p.update(gauge=self._pick(rng, "gauge", previous))
        return p

    def arm(self, index: int, t_h: float) -> FaultEvent:
        """Start event ``index`` at ``t_h``: build its perturbation."""
        e = self.events[index]
        e.onset_h = t_h
        cd_sd_nm = self.layout["cd_sd_nm"]
        e.perturbation = perturbation_of(e.kind, e.params, self.cfg, t_h, cd_sd_nm)
        return e

    def perturbations(self) -> list[Perturbation]:
        """Perturbations of every armed event (ended ones stay, with their end)."""
        return [e.perturbation for e in self.events if e.perturbation is not None]

    def active_on(
        self, entity_type: str, entity_id: str, t_h: float
    ) -> FaultEvent | None:
        """The active event whose culprit is this entity, if any."""
        for e in self.events:
            live = e.onset_h is not None and e.onset_h <= t_h and e.end_h is None
            if live and e.culprit() == (entity_type, entity_id):
                return e
        return None

    def end(self, event: FaultEvent, t_h: float, by: str) -> int | None:
        """End ``event`` at ``t_h``; return the next event of its segment to arm."""
        event.end_h, event.repaired_by = t_h, by
        event.perturbation.end_h = t_h
        i = self.events.index(event) + 1
        nxt = i < len(self.events) and self.events[i].segment == event.segment
        return i if nxt else None

    def touched(self, event: FaultEvent, t_h: float, sort_h: float | None) -> None:
        """Record a changed wafer (or reading if ``sort_h`` is None)."""
        if sort_h is None:
            event.readings += 1
        else:
            event.affected += 1
        first = event.first_affected_h is None
        event.first_affected_h = t_h if first else min(event.first_affected_h, t_h)
        if sort_h is not None and (
            event.first_sorted_h is None or sort_h < event.first_sorted_h
        ):
            event.first_sorted_h = sort_h

    def truth(self, horizon_h: float) -> list[dict[str, Any]]:
        """Sealed ground truth: each started event with its culprit and window."""
        out = []
        for i, e in enumerate(self.events):
            if e.onset_h is None or e.onset_h >= horizon_h:
                continue
            entity_type, entity = e.culprit()
            out.append(
                {
                    "event_id": i,
                    "fault_type": e.kind,
                    "segment": e.segment,
                    "plan_kind": e.plan_kind,
                    "onset_h": e.onset_h,
                    "end_h": e.end_h,
                    "repaired_by": e.repaired_by,
                    "entity_type": entity_type,
                    "entity_id": entity,
                    "params": e.params,
                    "first_affected_h": e.first_affected_h,
                    "first_sorted_h": e.first_sorted_h,
                    "affected_wafers": e.affected,
                    "affected_readings": e.readings,
                }
            )
        return out

    def which(self, perturbation: Perturbation) -> FaultEvent:
        """The event that owns a fault perturbation."""
        return next(e for e in self.events if e.perturbation is perturbation)
