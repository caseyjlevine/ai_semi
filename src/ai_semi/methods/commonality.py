"""Commonality analysis: the abstract's fixed screening workflow.

On each new sort readout it takes the lots sorted in the last ``window_h`` and asks
which deposition tool, scanner, etch chamber, supplier or product is over-represented
among low-yield lots: a one-sided Fisher exact test per entity, Benjamini-Hochberg
adjusted across all entities, with Kruskal-Wallis on lot yield per factor as supporting
evidence. Entities whose adjusted p is below alpha become leads. Alpha starts at the
textbook 0.01 and moves with this run's verdicts (:class:`ThresholdRule`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import false_discovery_control, fisher_exact, kruskal

from ai_semi.interfaces import Method
from ai_semi.methods.charts import ThresholdRule
from ai_semi.types import Decision, Request, Row

# Entity type -> the lot-route field that names it.
FACTORS = {
    "dep_tool": "dep",
    "scanner": "litho",
    "etch_chamber": "etch",
    "supplier": "supplier",
    "product": "product",
}


class Commonality(Method):
    """Fisher screens of lot yield against each lot's route and materials.

    Args:
        cfg: ``methods.toml`` (``[commonality]`` and ``[threshold]``).
    """

    name = "commonality"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg["commonality"]
        self.rule = ThresholdRule(cfg["threshold"], self.cfg["start_alpha"])
        self.lots: dict[str, dict[str, Any]] = {}  # lot -> route, materials, etch time
        self.sorted: dict[str, list[float]] = {}  # lot -> [wafers, passed, sorted_h]
        self.repaired: dict[str, float] = {}  # entity -> last repair, h
        self.leads: list[Request] = []
        self.alpha, self.dirty = self.cfg["start_alpha"], False

    def step(self, now_h: float, rows: list[Row]) -> Decision:
        for row in rows:
            self._observe(row)
        if (
            self.rule.next_h is None
            and len(self._window(now_h)) >= 2 * self.cfg["min_lots"]
        ):
            self.rule.begin(now_h)  # warm-up over: enough sorted lots to test
        alpha = self.rule.update(now_h, rows, self.log)
        if self.dirty or not math.isclose(alpha, self.alpha):
            self.alpha, self.dirty = alpha, False
            self.leads = self._analyse(now_h)
        live = [
            r
            for r in self.leads
            if r.evidence["last_low_h"] > self.repaired.get(r.entity_id, -1)
        ]
        return Decision(live)

    def _observe(self, row: Row) -> None:
        v = row.values
        if row.source == "lot_history" and v["step"] in (
            "start",
            "dep",
            "litho",
            "etch",
        ):
            lot = self.lots.setdefault(v["lot_id"], {})
            lot.update(supplier=v["supplier"], product=v["product"])
            if v["step"] != "start":
                lot[v["step"]] = v["chamber_id"]
            if v["step"] == "etch":
                lot["etch_h"] = v["move_out_h"]
        elif row.source == "sort":
            entry = self.sorted.setdefault(v["lot_id"], [0, 0, row.known_at_h])
            entry[0], entry[1], entry[2] = (
                entry[0] + 1,
                entry[1] + int(v["pass"]),
                row.known_at_h,
            )
            self.dirty = True
        elif row.source == "maintenance" and v["kind"] == "repair":
            self.repaired[v["chamber_id"]] = row.known_at_h
            self.dirty = True

    def _window(self, now_h: float) -> list[dict[str, Any]]:
        """Lots sorted in the window, with their route and pass fraction."""
        out = []
        for lot_id, (n, passed, sorted_h) in self.sorted.items():
            lot = self.lots.get(lot_id, {})
            if "etch" in lot and sorted_h >= now_h - self.cfg["window_h"]:
                out.append(lot | {"yield": passed / n})
        return out

    def _analyse(self, now_h: float) -> list[Request]:
        cfg, lots = self.cfg, self._window(now_h)
        if len(lots) < 2 * cfg["min_lots"]:
            return []
        yields = np.array([lot["yield"] for lot in lots])
        low = yields < cfg["low_yield_frac"]
        if not low.any():
            return []
        tests = []
        for entity_type, field in FACTORS.items():
            levels = np.array([lot.get(field, "") for lot in lots])
            groups = [yields[levels == v] for v in np.unique(levels)]
            spread = len(groups) > 1 and np.ptp(yields) > 0
            kw_p = float(kruskal(*groups).pvalue) if spread else 1.0
            for value in np.unique(levels):
                member = levels == value
                if member.sum() < cfg["min_lots"] or not value:
                    continue
                table = [
                    [int((low & member).sum()), int((~low & member).sum())],
                    [int((low & ~member).sum()), int((~low & ~member).sum())],
                ]
                p = float(fisher_exact(table, alternative="greater")[1])
                last_low = (
                    max(
                        lot["etch_h"]
                        for lot, m, lo in zip(lots, member, low, strict=True)
                        if m and lo
                    )
                    if (low & member).any()
                    else -math.inf
                )
                tests.append((entity_type, str(value), p, kw_p, last_low))
        if not tests:
            return []
        adjusted = false_discovery_control([t[2] for t in tests], method="bh")
        leads = []
        for (entity_type, value, p, kw_p, last_low), p_adj in zip(
            tests, adjusted, strict=True
        ):
            if p_adj < self.alpha and math.isfinite(last_low):
                evidence = {
                    "rule": "fisher_bh",
                    "p": p,
                    "p_adj": float(p_adj),
                    "kruskal_p": kw_p,
                }
                leads.append(
                    Request(
                        "inspect",
                        entity_type,
                        value,
                        1.0 - float(p_adj),
                        evidence=evidence | {"last_low_h": last_low},
                    )
                )
        known = {r.entity_id for r in self.leads}
        for r in leads:
            if r.entity_id not in known:
                self.log(
                    "alarm",
                    entity_id=r.entity_id,
                    rule="fisher_bh",
                    p_adj=r.evidence["p_adj"],
                )
        return sorted(leads, key=lambda r: r.evidence["p_adj"])
