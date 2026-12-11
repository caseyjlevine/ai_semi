"""Status quo and SPC, the two methods of the core."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from ai_semi.interfaces import Method
from ai_semi.methods.charts import ControlCharts, ThresholdRule, alpha_to_sigma
from ai_semi.methods.helpers import value_columns
from ai_semi.released import ReleasedTables
from ai_semi.types import Decision, Request, Row


def _bonf_ewma_limit(limit: float, lam: float, phase1_n: int, ratio: float) -> float:
    """Phase-I/II Student-t Bonferroni limit for ``40`` vs ``5`` EWMA charts."""
    df = max(phase1_n - 2, 1)
    scale = math.sqrt(1.0 + (2.0 - lam) / (lam * phase1_n))
    p = student_t.sf(limit / scale, df) * ratio
    return float(scale * student_t.isf(max(p, 1e-300), df))


class StatusQuo(Method):
    """Waits for sort: never requests anything (the fab repairs after sort)."""

    name = "status_quo"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg

    def step(self, now_h: float, rows: list[Row]) -> Decision:
        return Decision()


class SPC(Method):
    """Per-chamber EWMA charts on lot sensor means and on drift-compensated depth.

    Sensor charts re-learn after each wet clean (benign post-clean shifts) and every
    chart after a repair. An alarm makes the chamber a lead, scored by its strongest
    recent alarm weighted by recency. The limit follows the run's own verdicts
    (:class:`ThresholdRule`), starting from Shewhart's 3 sigma.

    Args:
        cfg: ``[spc]`` and ``[threshold]`` settings.
    """

    name = "spc"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg["spc"]
        self.charts = ControlCharts(self.cfg["ewma_lambda"], self.cfg["phase1_n"])
        self.rule = ThresholdRule(cfg["threshold"], self.cfg["start_alpha"])
        self.tables = ReleasedTables()
        self.alarms: list[tuple[float, str, float, str]] = []
        self.depth_seen = 0
        self.lots: dict[str, list[dict[str, float]]] = {}  # lot -> sensor means so far
        self.done_lots: dict[str, list[str]] = {}  # chamber -> completed cycle lot_ids

    def step(self, now_h: float, rows: list[Row]) -> Decision:
        self.tables.add(rows)
        alpha = self.rule.update(now_h, rows, self.log)
        limit = alpha_to_sigma(alpha)
        has_etch = any(
            r.source == "lot_history" and r.values.get("step") == "etch" for r in rows
        )
        ts = self.tables.view("trace_stats") if has_etch else None
        ts_cols = value_columns(ts) if ts is not None and not ts.empty else []
        ts_limit = (
            _bonf_ewma_limit(
                limit, self.cfg["ewma_lambda"], self.cfg["phase1_n"], 5.0 / len(ts_cols)
            )
            if ts_cols
            else limit
        )
        for row in rows:
            v = row.values
            if row.source == "sensor":
                means = {k: x for k, x in v.items() if k.endswith("_mean")}
                self.lots.setdefault(v["lot_id"], []).append(means)
            elif row.source == "maintenance" and v["kind"] in ("wet_clean", "repair"):
                self._reset(v["chamber_id"], v["kind"])
            elif row.source == "lot_history" and v.get("step") == "etch":
                self._lot(now_h, v, limit, ts, ts_cols, ts_limit)
        self._depth(now_h, limit)
        return Decision(self._leads(now_h))

    def _reset(self, chamber: str, kind: str) -> None:
        self.done_lots.pop(chamber, None)
        if kind == "repair":
            self.charts.reset(chamber)
        else:
            for key in [
                k
                for k in self.charts.charts
                if k[0] == chamber and k[1] != "depth_resid"
            ]:
                del self.charts.charts[key]

    def _lot(
        self,
        now_h: float,
        hist: dict,
        limit: float,
        ts=None,
        ts_cols: list[str] = (),
        ts_limit: float | None = None,
    ) -> None:
        """Chart the lot's clean-cycle-removed trace summaries (or 5 sensor means)."""
        wafers = self.lots.pop(hist["lot_id"], [])
        ch = hist["chamber_id"]
        done = self.done_lots.setdefault(ch, [])
        done.append(hist["lot_id"])
        if ts is not None and len(ts_cols):
            sub = ts[ts["lot_id"].isin(done)]
            if not sub.empty:
                self._trace_cycle(now_h, ch, sub, done, ts_cols, ts_limit or limit)
                return
        for column in wafers[0] if wafers else []:
            mean = sum(w[column] for w in wafers) / len(wafers)
            self._point(now_h, ch, column, mean, limit)

    def _trace_cycle(
        self,
        now_h: float,
        chamber: str,
        sub,
        done: list[str],
        cols: list[str],
        limit: float,
    ) -> None:
        """Evaluate cycle EWMA on detrended completed-lot ``trace_stats``."""
        n, lam = self.cfg["phase1_n"], self.cfg["ewma_lambda"]
        if len(done) <= n:
            return
        grouped = sub.groupby("lot_id", sort=False)[cols].mean()
        lots = grouped.reindex([lid for lid in done if lid in grouped.index]).to_numpy(
            np.float64
        )
        if len(lots) <= n:
            return
        self.rule.begin(now_h)
        mu = lots[:n].mean(axis=0)
        sd = np.maximum(lots[:n].std(axis=0, ddof=1), 1e-12)
        ewma = mu.copy()
        for row in lots[n:]:
            ewma = lam * row + (1.0 - lam) * ewma
        zs = (ewma - mu) / (sd * math.sqrt(lam / (2.0 - lam)))
        for idx in np.flatnonzero(np.abs(zs) > limit):
            z, col = float(zs[int(idx)]), cols[int(idx)]
            self.alarms.append((now_h, chamber, abs(z), col))
            self.log(
                "alarm",
                entity_id=chamber,
                rule=f"ewma {col}",
                z=round(z, 3),
                limit_sd=round(limit, 3),
            )

    def _depth(self, now_h: float, limit: float) -> None:
        depth = self.tables.depth()
        if len(depth) <= self.depth_seen:
            return
        for r in depth.iloc[self.depth_seen :].itertuples():
            self._point(now_h, r.chamber_id, "depth_resid", float(r.depth_resid), limit)
        self.depth_seen = len(depth)

    def _point(
        self, now_h: float, chamber: str, variable: str, value: float, limit: float
    ) -> None:
        z = self.charts.add(chamber, variable, value)
        if z is None:
            return
        self.rule.begin(now_h)
        if abs(z) > limit:
            self.alarms.append((now_h, chamber, abs(z), variable))
            self.log(
                "alarm",
                entity_id=chamber,
                rule=f"ewma {variable}",
                z=round(z, 3),
                limit_sd=round(limit, 3),
            )

    def _leads(self, now_h: float) -> list[Request]:
        cfg, best = self.cfg, {}
        self.alarms = [a for a in self.alarms if a[0] > now_h - cfg["lead_window_h"]]
        for t, chamber, z, variable in self.alarms:
            score = z * math.exp(-(now_h - t) / cfg["recency_h"])
            if score > best.get(chamber, (0.0, 0.0, ""))[0]:
                best[chamber] = (score, z, variable)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])
        return [
            Request(
                "inspect",
                "etch_chamber",
                chamber,
                float(1 - 2 * norm.sf(z)),
                evidence={"rule": f"ewma {var}", "z": round(z, 3)},
            )
            for chamber, (_, z, var) in ranked
        ]
