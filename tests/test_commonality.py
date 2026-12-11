"""Commonality: a planted bad chamber is found, a null is not, a repair clears it."""

from __future__ import annotations

import numpy as np

from ai_semi.config import load
from ai_semi.context import EventLog, RunContext
from ai_semi.methods.commonality import Commonality
from ai_semi.types import Row

CHAMBERS = ["C1", "C2", "C3", "C4"]


def lot_rows(lot: int, chamber: str, passed: int, t_h: float) -> list[Row]:
    """One lot's route (dep, litho, etch) and its 10 sorted wafers."""
    lot_id = f"L{lot}"
    base = {"lot_id": lot_id, "supplier": "s1", "product": "p1", "move_out_h": t_h}
    rows = [
        Row("lot_history", t_h, base | {"step": "start", "chamber_id": ""}),
        Row("lot_history", t_h, base | {"step": "dep", "chamber_id": f"D{lot % 3}"}),
        Row("lot_history", t_h, base | {"step": "litho", "chamber_id": f"S{lot % 2}"}),
        Row("lot_history", t_h, base | {"step": "etch", "chamber_id": chamber}),
    ]
    sort = [{"lot_id": lot_id, "pass": i < passed} for i in range(10)]
    return rows + [Row("sort", t_h + 100.0, s) for s in sort]


def run(rows: list[Row], now_h: float = 200.0) -> Commonality:
    method = Commonality(load("methods"))
    method.bind(RunContext("commonality", None, EventLog()))
    method.last = method.step(now_h, rows)
    return method


def test_commonality_finds_planted_chamber():
    rows = []
    for lot in range(32):
        chamber = CHAMBERS[lot % 4]
        rows += lot_rows(lot, chamber, 5 if chamber == "C3" else 10, float(lot))
    method = run(rows)
    top = method.last.requests[0]
    assert (top.entity_type, top.entity_id) == ("etch_chamber", "C3")
    assert top.p_real > 0.99 and top.evidence["p_adj"] < 0.01
    assert any(e["kind"] == "alarm" for e in method.ctx.events.events)


def test_commonality_null_gives_no_leads():
    rng = np.random.default_rng(3)
    rows = []
    for lot in range(40):
        passed = 6 if rng.random() < 0.2 else 10
        rows += lot_rows(lot, CHAMBERS[lot % 4], passed, float(lot))
    assert run(rows).last.requests == []


def test_commonality_repair_clears_lead_until_new_low_lots():
    rows = []
    for lot in range(32):
        chamber = CHAMBERS[lot % 4]
        rows += lot_rows(lot, chamber, 5 if chamber == "C3" else 10, float(lot))
    repair = {"chamber_id": "C3", "kind": "repair", "tool_id": "T", "start_h": 150.0}
    rows.append(Row("maintenance", 150.0, repair | {"end_h": 158.0}))
    assert "C3" not in {r.entity_id for r in run(rows).last.requests}
