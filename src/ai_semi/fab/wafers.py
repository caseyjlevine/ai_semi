"""Per-wafer rows of the line: what each step releases and the sealed wafer record.

Yield link: one spec, on each wafer's final CD, fault or not. The etch value
``y`` already is the final CD's fraction off ``Pools.cd_mean_nm``; a scanner's fault
shift (``cd`` less its nominal) adds to it. A wafer outside ``spec.cd_limits_nm`` fails
sort and gets a failing map. Die yield is the product's base plus the supplier's offset
plus noise, less the failed-die fraction times the supplier's sensitivity. The in-line
defect row shows physical defects only; the failing map shows on the sort row.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ai_semi.adapters.small import pack_map
from ai_semi.config import keyed
from ai_semi.fab.layout import Machine, Pools
from ai_semi.fab.plans import apply_all
from ai_semi.fab.traces import make_wafer_trace
from ai_semi.types import Row

CENTRE_RADIUS = 0.6  # of the wafer radius; failed dies outside count as edge


def background_mask(pools: Pools, obs: dict, rng: np.random.Generator) -> np.ndarray:
    """Failed dies of a normal wafer: sparse random fails, sometimes a thin pattern."""
    mask = (rng.random(pools.area.shape) < obs["background_defect_frac"]) & pools.area
    if rng.random() < obs["background_pattern_prob"]:
        thin = rng.uniform(*obs["background_pattern_thin"])
        pattern = pools.map(str(rng.choice(obs["background_patterns"])), rng)
        mask = mask | (pattern & (rng.random(mask.shape) < thin))
    return mask


def edge_mask(size: int) -> np.ndarray:
    """Dies outside the centre disc."""
    centres = (np.arange(size) + 0.5) / size * 2 - 1
    return np.hypot(*np.meshgrid(centres, centres)) > CENTRE_RADIUS


class WaferMaker:
    """Builds released rows and the sealed record for each wafer at each step.

    Args:
        cfg: The fab config.
        pools: Dataset rows by machine type.
        seed: Run seed (draws are keyed by wafer, so arms stay paired).
    """

    def __init__(self, cfg: dict[str, Any], pools: Pools, seed: int) -> None:
        self.cfg, self.pools, self.seed = cfg, pools, seed
        self.records: dict[str, dict[str, Any]] = {}
        self.dep_cursor: dict[str, int] = {}
        self.edge = edge_mask(pools.area.shape[0])
        self.pending_traces: list[tuple[float, dict[str, Any], np.ndarray]] = []

    def dep(self, m: Machine, lot: dict, uid: str, t_h, perts, gauges) -> list[Row]:
        """A dep-role row for the deposition tool (walked in time order, jittered) and
        an assumed film reading from it (no dataset has film; see fab.toml)."""
        pools, rng = self.pools, keyed(self.seed, "dep", uid)
        start = int(keyed(self.seed, "dep_start", m.mid).integers(len(pools.dep)))
        i = self.dep_cursor.setdefault(m.mid, start)
        self.dep_cursor[m.mid] = i + 1
        noise = rng.normal(0, pools.jitter, len(pools.dep_cols))
        values = (pools.dep[i % len(pools.dep)] + noise).round(5).tolist()
        self.records[uid] = {"wafer_uid": uid, "lot_id": lot["lot_id"]}
        self.records[uid] |= {"product": lot["product"], "supplier": lot["supplier"]}
        self.records[uid] |= {"dep_tool": m.mid, "dep_end_h": t_h, "event_ids": []}
        head = {"wafer_uid": uid, "lot_id": lot["lot_id"], "tool_id": m.mid}
        obs = self.cfg["observe"]
        film = {"film": values[obs["film_feature"]] * obs["film_sd_frac"]}
        ctx = ("dep", t_h, m.mid, lot["product"], 0, 0.0)
        apply_all(perts, film, {"film": obs["film_sd_frac"]}, ctx)
        known = t_h + float(rng.uniform(*obs["metrology_delay_h"]))
        reading = {"wafer_uid": uid, "lot_id": lot["lot_id"], "kind": "film"}
        reading |= {"metrology_tool_id": str(rng.choice(gauges)), "requested": False}
        um = round(obs["film_nominal_um"] * (1.0 + film["film"]), 6)
        reading |= {"measured_h": known, "mean_um": um}
        dep_row = head | dict(zip(pools.dep_cols, values, strict=True))
        return [Row("dep", t_h, dep_row), Row("metrology", known, reading)]

    def litho(self, m: Machine, lot: dict, uid: str, t_h: float, perts, plan) -> list:
        """Exposure record; the CD after develop comes from the measured VM CDs."""
        rng, pools = keyed(self.seed, "litho", uid), self.pools
        cd = float(rng.choice(pools.cd)) + rng.normal(0, pools.jitter * pools.sd["cd"])
        values = {"cd": cd}
        hit, _ = apply_all(
            perts, values, pools.unit, ("litho", t_h, m.mid, lot["product"], 0, 0.0)
        )
        rec = self.records[uid]
        rec.update(scanner=m.mid, litho_end_h=t_h, cd=values["cd"], cd_nominal=cd)
        rec["event_ids"] += [plan.events.index(plan.which(p)) for p in hit if p.fault]
        row = {"wafer_uid": uid, "lot_id": lot["lot_id"], "scanner_id": m.mid}
        return [Row("litho", t_h, row | {"product": lot["product"]})]

    def etch(
        self, m: Machine, lot, uid, slot, t_h, benign, faults, plan, seg_seed=None
    ) -> list[Row]:
        """Sensor row, defect inspection, sort result; returns the released rows."""
        rng, obs, unit = (
            keyed(self.seed, "etch", uid),
            self.cfg["observe"],
            self.pools.unit,
        )
        values = self.pools.etch(m.cursor, m.wafers_since_clean, rng)
        wsc, draw = m.wafers_since_clean, float(rng.random())
        ctx = ("etch", t_h, m.mid, lot["product"], wsc, draw)
        apply_all(benign, values, unit, ctx)
        nominal_y = values["y"]
        hit, pattern = apply_all(faults, values, unit, ctx)
        rec = self.records[uid]
        rec["event_ids"] += [plan.events.index(plan.which(p)) for p in hit]
        rec.update(chamber=m.mid, etch_end_h=t_h, y=values["y"], y_nominal=nominal_y)
        zero = self.pools.cd_mean_nm
        rec["cd_final_nm"] = zero * (1.0 + values["y"] + rec["cd"] - rec["cd_nominal"])
        nominal_mask = background_mask(self.pools, obs, rng)
        physical, mask, nominal_mask, cause = self._masks(
            rec, zero * (1.0 + nominal_y), nominal_mask, pattern, rng
        )
        yld, nominal, sort_h = self._sort(lot, mask, nominal_mask, t_h, rng)
        lo, hi = self.cfg["spec"]["cd_limits_nm"]
        bar = self.cfg["spec"]["wafer_pass_die_yield"]
        passed = lo <= rec["cd_final_nm"] <= hi and yld >= bar
        pass_nominal = lo <= zero * (1.0 + nominal_y) <= hi and nominal >= bar
        affected = bool(rec["event_ids"])
        rec.update(
            die_yield=yld, passed=passed, pass_nominal=pass_nominal, sort_h=sort_h
        )
        rec.update(target_um=self.cfg["products"][lot["physics"]][0], affected=affected)
        rec["lost_to_fault"] = affected and pass_nominal and not passed
        rec["loss_cause"] = "" if passed else (cause or "random")
        head = {"wafer_uid": uid, "lot_id": lot["lot_id"], "product": lot["product"]}
        sensors = {s: round(float(values[s]), 5) for s in self.pools.sensors}
        where = {"slot": slot, "tool_id": m.tool_id, "chamber_id": m.mid, "end_h": t_h}
        rows = [Row("sensor", t_h, head | where | sensors)]
        tcfg = self.cfg.get("traces") or {}
        if tcfg.get("enabled"):
            s_fn = seg_seed or (lambda p: self.seed)
            trace, stats = make_wafer_trace(
                self.pools,
                self.seed,
                uid,
                sensors,
                [*benign, *faults],
                ("etch", t_h, m.mid, lot["product"], wsc),
                float(tcfg.get("shape_k", 1.0)),
                s_fn,
            )
            rows.append(Row("trace_stats", t_h, head | where | stats))
            meta = head | where | {"known_at_h": t_h}
            if not hasattr(self, "pending_traces"):
                self.pending_traces = []
            self.pending_traces.append((t_h, meta, trace))
        if slot in obs["inspection_slots"]:
            known = t_h + float(rng.uniform(*obs["inspection_delay_h"]))
            counts = {
                "defect_count": int(physical.sum()),
                "edge_count": int((physical & self.edge).sum()),
            }
            defect = {"wafer_uid": uid, "lot_id": lot["lot_id"], "chamber_id": m.mid}
            defect |= counts | {"map_packed": pack_map(physical)}
            rows.append(Row("defect", known, defect))
        params = self.pools.params[int(rng.integers(len(self.pools.params)))]
        sort = {"die_yield": round(yld, 5), "pass": bool(passed)}
        sort["map_packed"] = pack_map(mask)  # failed dies, the spec's failures too
        sort |= {c: float(v) for c, v in zip(self.pools.sort_cols, params, strict=True)}
        return rows + [Row("sort", sort_h, head | sort)]

    def _masks(self, rec: dict, nominal_nm: float, background, pattern: str, rng):
        """Failed dies: physical (background and a fault's defect pattern), at sort
        (plus a failing map when the final CD is outside the spec), and at sort without
        the fault (``nominal_nm``, the CD without it); and the loss cause."""
        spec, cause = self.cfg["spec"], ""
        lo, hi = spec["cd_limits_nm"]
        physical = background
        if pattern:
            physical, cause = physical | self.pools.map(pattern, rng), "defects"
        fail_class = str(rng.choice(spec["fail_patterns"]))  # drawn always: arms pair
        failing = self.pools.map(fail_class, rng, spec["fail_min_frac"])
        mask, nominal = physical, background
        if not lo <= rec["cd_final_nm"] <= hi:
            mask, cause = physical | failing, "cd_spec"
        if not lo <= nominal_nm <= hi:
            nominal = background | failing
        return physical, mask, nominal, cause

    def _sort(self, lot: dict, mask, nominal_mask, t_h: float, rng) -> tuple:
        """Die yield with and without the fault, and when sort reports it, hours."""
        spec, area = self.cfg["spec"], self.pools.area.sum()
        base = self.cfg["products"][lot["physics"]][1]
        offset, sens = self.cfg["suppliers"][lot["supplier"]]
        level = base + offset + rng.normal(0, spec["die_yield_noise_sd"])
        yld = float(np.clip(level - mask.sum() / area * sens, 0, 1))
        nominal = float(np.clip(level - nominal_mask.sum() / area * sens, 0, 1))
        sort_h = t_h + float(rng.uniform(*self.cfg["observe"]["sort_delay_h"]))
        return yld, nominal, sort_h

    def reading(self, kind, uid, t_h, gauges, faults, plan, requested: bool) -> Row:
        """One gauge reading of an etched (depth) or exposed (CD) wafer."""
        rec = self.records[uid]
        rng = keyed(self.seed, "reading", kind, uid, round(t_h, 6))
        gauge = str(rng.choice(gauges))
        values = {"reading": 0.0}
        if kind == "etch_depth":
            ctx = ("metrology", t_h, gauge, "", 0, 0.0)
            for p in apply_all(faults, values, self.pools.unit, ctx)[0]:
                plan.touched(plan.which(p), t_h, None)
                rec.setdefault("affected_gauge", gauge)
                rec.setdefault("affected_reading_h", t_h)
            base, target = rec["y"], rec["target_um"]
        else:  # the litho CD, in um of the target
            base, target = rec["cd"], self.cfg["spec"]["cd_target_nm"] / 1000.0
        noise = rng.normal(0, self.pools.gauge_sd)
        value = round(float(target * (1 + base + values["reading"] + noise)), 6)
        row = {"wafer_uid": uid, "lot_id": rec["lot_id"], "kind": kind}
        row |= {"metrology_tool_id": gauge, "requested": requested}
        row |= {"measured_h": t_h, "mean_um": value}
        return Row("metrology", t_h, row)
