"""Fixed script: every screen on every entity, then the checker; no LLM.

Every ``sweep_every_h`` it runs :func:`compare` on each configured screen (a view, an
entity type, value columns) over the last ``window_h``. A finding with two-sided p
below ``screen_p`` is registered with the :class:`Checker` in its observed direction
(the strongest few per sweep). Only accepted claims become leads, P(real) = E / (1 + E).
Each sweep it also asks for depth readings of the wafers the GP-EI chooser picks.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm

from ai_semi.engineer import tool_of
from ai_semi.interfaces import Method
from ai_semi.methods.attention import stream_of
from ai_semi.methods.charts import ThresholdRule
from ai_semi.methods.checker import Checker, Hypothesis
from ai_semi.methods.helpers import compare, pick_wafers, value_columns
from ai_semi.released import ReleasedTables
from ai_semi.types import Decision, Request, Row

CLOSES = ("engineer_verdict", "repair")  # maintenance kinds that end an entity's claims


class FixedScript(Method):
    """Screens, checker and wafer chooser in a fixed order.

    Args:
        cfg: ``methods.toml`` (``[fixed_script]``, ``[checker]``, ``[threshold]``).
    """

    name = "fixed_script"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg, self.checker = cfg["fixed_script"], Checker(cfg["checker"])
        self.rule = ThresholdRule(cfg["threshold"], cfg["checker"]["start_alpha"])
        self.tables = ReleasedTables()
        self.next_sweep_h = 0.0
        self.focus: dict[str, str] | None = None  # tool -> its one stream

    def step(self, now_h: float, rows: list[Row]) -> Decision:
        self.tables.add(rows)
        for row in rows:
            if row.source == "maintenance" and row.values["kind"] in CLOSES:
                self.checker.close(row.values["chamber_id"], row.known_at_h)
        alpha = self.rule.update(now_h, rows, self.log)
        requests = []
        if now_h >= self.next_sweep_h:
            self.next_sweep_h = now_h + self.cfg["sweep_every_h"]
            self._screen(now_h)
            requests += self._measure(now_h)
        self.checker.evaluate(self.tables, now_h, alpha, self.log)
        best: dict[str, Request] = {}
        for c in self.checker.accepted(now_h, self.cfg["lead_ttl_h"]):
            if c.hyp.entity_id not in best:  # claims come best first
                why = {
                    "claim_id": c.claim_id,
                    "column": c.hyp.column,
                    "e_value": c.e_value,
                }
                h = c.hyp
                best[h.entity_id] = Request(
                    "inspect", h.entity_type, h.entity_id, c.p_real, evidence=why
                )
        return Decision(list(best.values()) + requests)

    def _screen(self, now_h: float) -> None:
        """Register the strongest screen findings of the last window."""
        window = self.cfg["window_h"]
        min_t = now_h - window - self.checker.cfg["baseline_h"] - 24.0
        batches = [
            (self.cfg["screens"], self.cfg["max_claims_per_sweep"], False),
            (
                [["trace_stats", "etch_chamber", "chamber_id", []]],
                self.cfg.get("trace_claims_per_sweep", 3),
                True,
            ),
        ]
        for screens, cap, is_trace in batches:
            found = []
            for view, entity_type, entity_col, columns in screens:
                frame = self.tables.view(view)
                if frame.empty:
                    continue
                if "known_at_h" in frame:
                    frame = frame[frame["known_at_h"] >= min_t]
                cols = columns or [
                    c
                    for c in value_columns(frame)
                    if not (is_trace and c.endswith("_mean"))
                ]
                sp = (
                    0.02 * self.cfg["screen_p"] / len(cols)
                    if is_trace and cols
                    else self.cfg["screen_p"]
                )
                for column in cols:
                    if not self._in_focus(view, column):
                        continue
                    result = compare(frame, entity_col, column, now_h - window, now_h)
                    for entity, z in result["z"].dropna().items():
                        if not self._in_focus(view, column, entity_type, str(entity)):
                            continue
                        if 2 * norm.sf(abs(z)) < sp:
                            hyp = (view, column, entity_type, entity_col, str(entity))
                            found.append((abs(z), hyp, int(np.sign(z))))
            found.sort(key=lambda f: -f[0])
            for _, hyp, sign in found[:cap]:
                claim = Hypothesis(*hyp, sign, now_h - window, by=self.name)
                if self.checker.register(claim, self.tables, now_h, self.log):
                    self.rule.begin(now_h)
                    self.log(
                        "alarm", entity_id=claim.entity_id, rule=f"{hyp[0]}.{hyp[1]}"
                    )

    def _in_focus(
        self, view: str, column: str, entity_type: str = "", entity: str = ""
    ) -> bool:
        """Whether a column (on an entity's tool, if given) is a stream in focus: with
        ``focus`` set (the human arm), each tool screens only its one stream
        this sweep; a column's stream is the focused name it starts with, else its
        view."""
        if self.focus is None:
            return True
        stream = stream_of(view, column, self.focus.values())
        if not entity:
            return stream in self.focus.values()
        return self.focus.get(tool_of(entity_type, entity)) == stream

    def _measure(self, now_h: float) -> list[Request]:
        """Ask for depth readings of the recent wafers GP-EI rates most informative."""
        sensor = self.tables.table("sensor")
        if sensor.empty:
            return []
        new = sensor[sensor["known_at_h"] > now_h - self.cfg["sweep_every_h"]]
        k = self.cfg["metrology_per_sweep"]
        uids = pick_wafers(sensor, self.tables.depth(), new, k)
        return (
            [Request("metrology", uids=uids, evidence={"rule": "gp_ei"})]
            if uids
            else []
        )
