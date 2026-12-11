"""The default ranker: probability the lead is real x the entity's recent throughput."""

from __future__ import annotations

from collections import deque
from typing import Any

from ai_semi.interfaces import Ranker
from ai_semi.types import Request, Row

COLUMN = {
    "etch": ("etch_chamber", "chamber_id"),
    "dep": ("dep_tool", "tool_id"),
    "litho": ("scanner", "tool_id"),
}


def reorder(ranked: list[Request], scored: list[Request]) -> list[Request]:
    """A world model's order of the leads it scored, inside the slots they hold in
    ``ranked``; the other leads keep their places, so units never mix. Stable: ties
    keep the throughput order."""
    ids = {id(r) for r in scored}
    slots = [i for i, r in enumerate(ranked) if id(r) in ids]
    best = sorted(
        (ranked[i] for i in slots), key=lambda r: -r.p_real * r.wafers_at_risk
    )
    out = list(ranked)
    for i, r in zip(slots, best, strict=True):
        out[i] = r
    return out


class ThroughputRanker(Ranker):
    """Wafers at risk = recent wafers an hour through the entity x ``horizon_h``.

    Args:
        cfg: ``[ranker]`` settings: ``window_h`` (throughput window) and ``horizon_h``.
        wafers_per_lot: Wafers in a lot (lot history counts lots).
    """

    name = "throughput"

    def __init__(self, cfg: dict[str, Any], wafers_per_lot: int = 25) -> None:
        self.window_h, self.horizon_h, self.per_lot = (
            cfg["window_h"],
            cfg["horizon_h"],
            wafers_per_lot,
        )
        self.moves: deque[tuple[float, str, str]] = deque()

    def rate_wph(self, entity_type: str, entity_id: str, now_h: float) -> float:
        """Wafers an hour through the entity over the last ``window_h``."""
        lots = sum(
            1
            for t, kind, eid in self.moves
            if kind == entity_type and eid == entity_id and t > now_h - self.window_h
        )
        return lots * self.per_lot / self.window_h

    def rank(
        self, now_h: float, requests: list[Request], rows: list[Row]
    ) -> list[Request]:
        for row in rows:
            v = row.values
            if row.source == "lot_history" and v.get("step") in COLUMN:
                kind, column = COLUMN[v["step"]]
                self.moves.append((row.known_at_h, kind, v[column]))
                self.moves.append((row.known_at_h, "supplier", v["supplier"]))
        while self.moves and self.moves[0][0] <= now_h - self.window_h:
            self.moves.popleft()
        for r in requests:
            r.wafers_at_risk = (
                self.rate_wph(r.entity_type, r.entity_id, now_h) * self.horizon_h
            )
        return sorted(requests, key=lambda r: -r.p_real * r.wafers_at_risk)
