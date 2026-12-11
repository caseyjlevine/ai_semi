"""EWMA control charts and the in-run threshold rule shared by the methods."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from scipy.stats import norm

from ai_semi.types import FAULT_FOUND, Row

HOURS_PER_WEEK = 168.0


def alpha_to_sigma(alpha: float) -> float:
    """The two-sided normal limit, in SDs, whose tail is ``alpha`` (0.0027 -> 3)."""
    return float(norm.isf(alpha / 2.0))


def sigma_to_alpha(limit_sd: float) -> float:
    """Two-sided normal tail of a ``limit_sd`` limit."""
    return float(2.0 * norm.sf(limit_sd))


class ControlCharts:
    """EWMA charts keyed by (entity, variable); each learns its centre and spread from
    its first ``phase1_n`` points after a reset (Montgomery, Introduction to SQC).

    Args:
        lam: EWMA weight (0-1).
        phase1_n: Learning points per chart.
    """

    def __init__(self, lam: float, phase1_n: int) -> None:
        self.lam, self.phase1_n = lam, phase1_n
        self.charts: dict[tuple[str, str], dict[str, Any]] = {}

    def reset(self, entity: str) -> None:
        """Re-learn every chart of ``entity`` (after a clean or a repair)."""
        for key in [k for k in self.charts if k[0] == entity]:
            del self.charts[key]

    def add(self, entity: str, variable: str, value: float) -> float | None:
        """Add one point; return the EWMA's z score once the chart has learned."""
        if not math.isfinite(value):
            return None
        chart = self.charts.setdefault((entity, variable), {"learn": []})
        if len(chart["learn"]) < self.phase1_n:
            chart["learn"].append(value)
            if len(chart["learn"]) == self.phase1_n:
                n = self.phase1_n
                mean = sum(chart["learn"]) / n
                sd = math.sqrt(sum((v - mean) ** 2 for v in chart["learn"]) / (n - 1))
                chart.update(mean=mean, sd=max(sd, 1e-12), ewma=mean)
            return None
        chart["ewma"] = self.lam * value + (1 - self.lam) * chart["ewma"]
        return (chart["ewma"] - chart["mean"]) / (
            chart["sd"] * math.sqrt(self.lam / (2 - self.lam))
        )


class ThresholdRule:
    """A method's alpha, moved during the run by its own engineer verdicts.

    Adaptive conformal inference in log space (Gibbs & Candes 2021): once per
    ``period_h``, log alpha += step x (target per period - wrong inspections in the
    period), clipped to [alpha_min, alpha_max]. Each change is logged (``threshold``).

    Args:
        cfg: ``[threshold]`` settings.
        start_alpha: The method's textbook start.
    """

    def __init__(self, cfg: dict[str, Any], start_alpha: float) -> None:
        self.cfg, self.alpha = cfg, start_alpha
        self.next_h: float | None = None
        self.wrong_h: list[float] = []
        self.in_period = 0

    def begin(self, t_h: float) -> None:
        """Start updating (when the method's warm-up ends)."""
        if self.next_h is None:
            self.next_h = t_h + self.cfg["period_h"]

    def update(self, now_h: float, rows: list[Row], log: Callable[..., None]) -> float:
        """Count verdicts without a fault in ``rows``; apply due updates (each logged
        with the owning method's ``log``); return alpha."""
        for row in rows:
            if (
                row.source == "maintenance"
                and row.values.get("verdict", FAULT_FOUND) != FAULT_FOUND
            ):
                self.wrong_h.append(row.known_at_h)
                self.in_period += 1
        cfg = self.cfg
        while self.next_h is not None and now_h >= self.next_h:
            target = cfg["target_per_week"] * cfg["period_h"] / HOURS_PER_WEEK
            before = self.alpha
            log_alpha = math.log(self.alpha) + cfg["step"] * (target - self.in_period)
            self.alpha = min(
                max(math.exp(log_alpha), cfg["alpha_min"]), cfg["alpha_max"]
            )
            recent = sum(t > self.next_h - cfg["rate_window_h"] for t in self.wrong_h)
            log(
                "threshold",
                alpha_before=before,
                alpha_after=self.alpha,
                wrong_in_window=self.in_period,
                per_week=recent * HOURS_PER_WEEK / cfg["rate_window_h"],
                by="rule",
                reason=f"{self.in_period} wrong in the last {cfg['period_h']:g} h",
            )
            self.in_period = 0
            self.next_h += cfg["period_h"]
        return self.alpha
