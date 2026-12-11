"""The simulated engineers (one for the fab, or n per machine); holds at once."""

from __future__ import annotations

import math
from typing import Any

from ai_semi.interfaces import Plugin
from ai_semi.types import Action, Request

MACHINE_TYPES = ("etch_chamber", "dep_tool", "scanner")
CHAMBER_OF = "-chamber-"  # an etch chamber's id is its tool's, then this (layout.py)


def tool_of(entity_type: str, entity_id: str) -> str:
    """The tool an entity belongs to: an etch chamber's tool, else the entity itself."""
    if entity_type == "etch_chamber":
        return entity_id.split(CHAMBER_OF)[0]
    return entity_id


class Engineer(Plugin):
    """Turns accepted requests into timed actions on the source.

    A hold starts when the request arrives and lasts until the inspection ends; the
    inspection ends ``inspect_delay_h`` after an engineer is free (a gauge study takes
    ``gauge_study_h``): the fab's one engineer, or with ``engineers_per_machine`` n >= 1
    the first free of the machine's n, so machines never wait for each other. With
    ``per_tool`` the machine is the tool: an etch tool's two chambers share its
    engineers. The source answers each inspection with a verdict row.

    Args:
        cfg: ``[engineer]`` settings.
    """

    name = "engineer"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg, self.per_machine = cfg, int(cfg.get("engineers_per_machine", 0))
        if self.per_machine < 0:
            raise ValueError(f"engineers_per_machine must be >= 0: {self.per_machine}")
        self.per_tool = bool(cfg.get("per_tool", False))
        self.busy: dict[str, list[float]] = {}  # machine ("" = the fab) -> free at, h
        self.queue: list[Action] = []

    def submit(
        self, request: Request, hold: bool | str, request_id: int, now_h: float
    ) -> None:
        """Queue an inspection of the request's entity (and a hold/reroute if asked)."""
        delay = (
            self.cfg["gauge_study_h"]
            if request.entity_type == "metrology_tool"
            else self.cfg["inspect_delay_h"]
        )
        machine = request.entity_id if self.per_machine else ""
        if self.per_machine and self.per_tool:
            machine = tool_of(request.entity_type, request.entity_id)
        free = self.busy.setdefault(machine, [-math.inf] * max(self.per_machine, 1))
        first = free.index(min(free))
        done = free[first] = max(now_h, free[first]) + delay
        base = {
            "entity_type": request.entity_type,
            "entity_id": request.entity_id,
            "request_id": request_id,
        }
        mitigation = hold if isinstance(hold, str) else ("hold" if hold else "none")
        if mitigation in ("hold", "reroute"):
            self.queue.append(Action(mitigation, at_h=now_h, until_h=done, **base))
        self.queue.append(Action("inspect", at_h=done, until_h=done, **base))
        self.log(
            "inspection",
            request_id=request_id,
            entity_id=request.entity_id,
            done_h=done,
            hold=mitigation != "none",
        )

    def next_due_h(self) -> float:
        """When the next queued action is due (infinite if none)."""
        return min((a.at_h for a in self.queue), default=math.inf)

    def due(self, now_h: float) -> list[Action]:
        """Actions due by ``now_h``, in time order (removed from the queue)."""
        ready = sorted(
            (a for a in self.queue if a.at_h <= now_h + 1e-9), key=lambda a: a.at_h
        )
        self.queue = [a for a in self.queue if a.at_h > now_h + 1e-9]
        return ready
