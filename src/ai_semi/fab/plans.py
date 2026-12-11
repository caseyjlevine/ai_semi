"""Perturbations on machine streams: benign ones and the sealed fault plan.

Sizes are in nm of CD on ``y`` (etch output), ``cd`` (litho CD) and ``reading`` (gauge
error), and in their own SDs on sensor columns (see ``Pools.unit``). Method and agent
code must never import this module (required test d).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

FAULT_TYPES = (
    "single_bad_chamber",
    "confounded_tool_pair",
    "post_wet_clean_defects",
    "scanner_drift",
    "gauge_offset",
    "gauge_drift",
)
ENTITY_OF = {"chamber": "etch_chamber", "scanner": "scanner", "gauge": "metrology_tool"}


@dataclass
class Perturbation:
    """A change to one machine's stream (or one product's) between ``start_h`` and
    ``end_h``. Shapes: ``offset`` (full size), ``ramp`` (linear over ``ramp_h``),
    ``per_100_wafers`` (grows with wafers since the last clean), ``fade`` (a defect
    pattern map with probability ``p0 * exp(-wafers since clean / fade_wafers)``)."""

    kind: str
    step: str
    machine: str | None
    columns: dict[str, float]
    start_h: float
    end_h: float = math.inf
    shape: str = "offset"
    ramp_h: float = 1.0
    product: str | None = None
    fault: bool = False
    pattern: str = ""
    p0: float = 0.0
    fade_wafers: float = 1.0

    def on(self, step: str, t_h: float, machine: str, product: str = "") -> bool:
        """True if it acts on this step, time, machine and product."""
        return (
            step == self.step
            and self.start_h <= t_h < self.end_h
            and self.machine in (None, machine)
            and self.product in (None, product)
        )

    def share(self, t_h: float, wafers_since_clean: int) -> float:
        """How much of its size applies now (0-1, or growing for drift)."""
        if self.shape == "ramp":
            return min(max((t_h - self.start_h) / self.ramp_h, 0.0), 1.0)
        if self.shape == "per_100_wafers":
            return wafers_since_clean / 100.0
        if self.shape == "fade":
            return self.p0 * math.exp(-wafers_since_clean / self.fade_wafers)
        return 1.0


def apply_all(perts: list, values: dict, unit: dict, ctx: tuple) -> tuple[list, str]:
    """Apply every matching perturbation to ``values`` (in place).

    Args:
        perts: Perturbations to try.
        values: Column -> value (fractions for y and cd, raw units for sensors).
        unit: Column -> the value of one unit of size (``Pools.unit``).
        ctx: (step, t_h, machine, product, wafers since clean, uniform draw 0-1).

    Returns:
        (the perturbations that changed it, the pattern class a ``fade`` one switched
        on or "").
    """
    step, t_h, machine, product, wsc, draw = ctx
    changed, pattern = [], ""
    for pert in perts:
        if not pert.on(step, t_h, machine, product):
            continue
        share = pert.share(t_h, wsc)
        if pert.shape == "fade":
            if draw < share:
                changed.append(pert)
                pattern = pert.pattern
            continue
        hit = [c for c in pert.columns if c in values]
        for column in hit:
            values[column] += pert.columns[column] * share * unit[column]
        if hit and share > 0:
            changed.append(pert)
    return changed, pattern


class BenignPlan:
    """Benign perturbations: they move observations, never yield (``fault=False``)."""

    def __init__(self, cfg: dict[str, Any], layout: dict[str, Any]) -> None:
        self.cfg, self.layout = cfg, layout

    def drift(self, rng: np.random.Generator) -> list[Perturbation]:
        """Assumed drift between cleans, one per chamber (no dataset covers it):
        CD lost in nm per 100 wafers, and sensors by the gain per measured CD SD."""
        out, sensors = [], self.layout["sensors"][: self.cfg["drift_sensors"]]
        gain = self.cfg["drift_sensor_gain"] / self.layout["cd_sd_nm"]
        for chamber in self.layout["chambers"]:
            rate = float(rng.uniform(*self.cfg["drift_nm_per_100_wafers"]))
            columns = {"y": -rate} | {s: rate * gain for s in sensors}
            out.append(
                Perturbation(
                    "drift", "etch", chamber, columns, 0.0, shape="per_100_wafers"
                )
            )
        return out

    def segment(self, rng: np.random.Generator, start_h: float, span_h: float) -> list:
        """Recalibrations, recipe changes and a new product variant for one segment."""
        if not self.cfg["enabled"]:
            return []
        cfg, sensors, out = self.cfg, self.layout["sensors"], []
        for _ in range(
            int(rng.integers(cfg["recalibrations"][0], cfg["recalibrations"][1] + 1))
        ):
            size = float(rng.choice([-1, 1]) * rng.uniform(*cfg["offset_sd"]))
            out.append(
                Perturbation(
                    "recalibration",
                    "etch",
                    str(rng.choice(self.layout["chambers"])),
                    {str(rng.choice(sensors)): size},
                    start_h + float(rng.uniform(0.05, 0.95)) * span_h,
                )
            )
        for _ in range(
            int(rng.integers(cfg["recipe_changes"][0], cfg["recipe_changes"][1] + 1))
        ):
            product = str(rng.choice(self.layout["products"]))
            size = float(rng.uniform(*cfg["offset_sd"]))
            when = start_h + float(rng.uniform(0.1, 0.9)) * span_h
            out.append(
                Perturbation(
                    "recipe_change",
                    "etch",
                    None,
                    {sensors[0]: size},
                    when,
                    product=product,
                )
            )
        parent = str(rng.choice(self.layout["products"]))
        when = start_h + float(rng.uniform(0.1, 0.45)) * span_h
        size = float(rng.uniform(*cfg["offset_sd"]))
        out.append(
            Perturbation(
                "new_product",
                "etch",
                None,
                {sensors[1]: size},
                when,
                product=f"{parent}_v2",
            )
        )
        return out

    def post_clean(self, rng: np.random.Generator, chamber: str, t_h: float) -> list:
        """Maybe a sensor shift after a clean (it ends at the next clean)."""
        if not self.cfg["enabled"] or rng.random() >= self.cfg["post_clean_shift_prob"]:
            return []
        size = float(rng.choice([-1, 1]) * rng.uniform(*self.cfg["offset_sd"]))
        column = str(rng.choice(self.layout["sensors"]))
        return [Perturbation("post_clean_shift", "etch", chamber, {column: size}, t_h)]


@dataclass
class FaultEvent:
    """One planted fault: its draw, its window and what it touched."""

    kind: str
    params: dict[str, Any]
    plan_kind: str
    segment: int
    planned_h: float
    gap_h: float
    onset_h: float | None = None
    end_h: float | None = None
    repaired_by: str | None = None
    perturbation: Perturbation | None = None
    first_affected_h: float | None = None
    first_sorted_h: float | None = None
    affected: int = 0
    readings: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def culprit(self) -> tuple[str, str]:
        """(entity type, released ID) of the culprit."""
        for key, entity_type in ENTITY_OF.items():
            if key in self.params and key != "chamber":
                return entity_type, self.params[key]
        return "etch_chamber", self.params["chamber"]
