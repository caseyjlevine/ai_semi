"""Machines of the line, routing weights, and the dataset pools each machine reads."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ai_semi.types import Table


@dataclass
class Machine:
    """A deposition tool, scanner, etch chamber or gauge (released IDs only)."""

    mid: str
    kind: str
    tool_id: str
    wph: float
    held_until: float = -math.inf
    down_until: float = -math.inf
    wafers_since_clean: int = 0
    interval: float = 0.0
    cleans: int = 0
    cursor: list = field(default_factory=list)
    busy_until: float = -math.inf  # a single-wafer machine's wafer in process ends
    lot: str | None = None  # the lot a single-wafer machine is busy with
    queue: list = field(default_factory=list)  # lots waiting their turn, in order

    def free(self, t_h: float) -> bool:
        """Not held and not in a clean at ``t_h``."""
        return t_h >= self.held_until and t_h >= self.down_until


class Layout:
    """Random hex IDs, chamber pairs on etch tools, and the routing weights.

    Each deposition tool favours one chamber (the confounded pair). Chamber weights are
    balanced so each chamber's load matches its throughput (proportional fitting).
    """

    def __init__(self, cfg: dict[str, Any], rng: np.random.Generator) -> None:
        n_dep, n_sc = len(cfg["dep_wph"]), len(cfg["scanner_wph"])
        n_tools = len(cfg["etch_wph"]) // 2
        ids = [
            f"T{v:04X}"
            for v in rng.choice(
                16**4, n_dep + n_sc + n_tools + cfg["gauges"], replace=False
            )
        ]
        self.machines: dict[str, Machine] = {}
        self.dep_tools = self._add(ids[:n_dep], "dep", cfg["dep_wph"])
        self.scanners = self._add(
            ids[n_dep : n_dep + n_sc], "litho", cfg["scanner_wph"]
        )
        tools = ids[n_dep + n_sc : n_dep + n_sc + n_tools]
        self.chambers = [  # "T15BD-A" read as two tools
            f"{tools[k // 2]}-chamber-{'AB'[k % 2]}" for k in range(2 * n_tools)
        ]
        pairs = zip(self.chambers, cfg["etch_wph"], strict=True)
        for k, (chamber, wph) in enumerate(pairs):
            self.machines[chamber] = Machine(chamber, "etch", tools[k // 2], wph)
        self.gauges = ids[n_dep + n_sc + n_tools :]
        tool = {c: self.machines[c].tool_id for c in self.chambers}
        self.sisters = {
            c: [o for o in self.chambers if tool[o] == tool[c] and o != c]
            for c in self.chambers
        }
        order = rng.permutation(len(self.chambers))
        self.preferred = {
            d: self.chambers[order[i]] for i, d in enumerate(self.dep_tools)
        }
        self.affinity = {
            d: float(rng.uniform(*cfg["affinity_weight"])) for d in self.dep_tools
        }
        self.mult = self._balance()

    def _add(self, ids: list[str], kind: str, wph: list[float]) -> list[str]:
        for mid, rate in zip(ids, wph, strict=True):
            self.machines[mid] = Machine(mid, kind, mid, rate)
        return list(ids)

    def _balance(self, rounds: int = 300) -> dict[str, float]:
        dep = np.array([self.machines[d].wph for d in self.dep_tools])
        thr = np.array([self.machines[c].wph for c in self.chambers])
        aff = np.ones((len(dep), len(thr)))
        for i, d in enumerate(self.dep_tools):
            aff[i, self.chambers.index(self.preferred[d])] = self.affinity[d]
        mult = np.ones(len(thr))
        for _ in range(rounds):
            w = aff * thr * mult
            mult *= (thr / thr.sum()) / (
                (dep / dep.sum()) @ (w / w.sum(axis=1, keepdims=True))
            )
        return dict(zip(self.chambers, mult.tolist(), strict=True))

    def candidates(self, step: str, dep_tool: str) -> tuple[list[str], list[float]]:
        """Machines of a step and their routing weights for a lot from ``dep_tool``."""
        if step == "dep":
            return self.dep_tools, [self.machines[d].wph for d in self.dep_tools]
        if step == "litho":
            return self.scanners, [self.machines[s].wph for s in self.scanners]
        pref = self.preferred.get(dep_tool)
        weights = [
            self.machines[c].wph
            * self.mult[c]
            * (self.affinity[dep_tool] if c == pref else 1.0)
            for c in self.chambers
        ]
        return self.chambers, weights

    def facts(self, sensors: list[str], products: list[str]) -> dict[str, Any]:
        """The plain lists the plans and the truth need."""
        return {
            "chambers": self.chambers,
            "sisters": self.sisters,
            "dep_tools": self.dep_tools,
            "preferred": self.preferred,
            "scanners": self.scanners,
            "gauges": self.gauges,
            "sensors": sensors,
            "products": products,
        }


class Pools:
    """The role tables (``cfg["roles"]``, shapes in ``types.ROLES``) arranged for
    drawing rows per machine.

    Etch: the etch role's sequences per source chamber, walked in run order from a
    random clean start after each clean; the first ``after_clean_wafers`` get a
    post-clean lot's offset added to ``y``. Scanner CD: the measured etch values. Dep:
    the dep role's rows in time order. Maps: masks by class. Sort: the sort role's rows.

    ``y`` and ``cd`` are CD fractions off ``cd_mean_nm``. ``unit`` is the value of one
    unit of a perturbation's size per column: nm for ``y``, ``cd`` and ``reading``,
    the column's SD for a sensor.
    """

    def __init__(self, tables: dict[str, Table], cfg: dict[str, Any]) -> None:
        roles = cfg["roles"]
        vm = tables[roles["etch"]]
        etch = vm.frame[vm.frame["kind"] == "etch"].sort_values(["group", "order"])
        self.sensors: list[str] = vm.extra["sensors"]
        self.trace_profile = vm.extra.get("trace_profile")
        self.trace_noise_sd = vm.extra.get("trace_noise_sd")
        self.seq = {
            g: (f[self.sensors].to_numpy(float), f["y"].to_numpy(float))
            for g, f in etch.groupby("group")
        }
        # Clean starts per source chamber (its first row if the data show no clean).
        self.starts = {
            g: np.flatnonzero(f["wafers_since_clean"].to_numpy() == 0)
            if (f["wafers_since_clean"] == 0).any()
            else np.array([0])
            for g, f in etch.groupby("group")
        }
        self.sd = {
            "y": float(etch["y"].std()),
            **{s: float(etch[s].std()) for s in self.sensors},
        }
        self.cd = etch.loc[etch["measured"], "y"].to_numpy(float)
        self.sd["cd"] = float(self.cd.std())
        gauge = vm.frame.loc[vm.frame["kind"] == "gauge", "y"]
        self.gauge_sd = float(gauge.std())
        self.cd_mean_nm = float(vm.extra["cd_mean_nm"])
        self.cd_sd_nm = self.sd["cd"] * self.cd_mean_nm  # of the measured CDs
        nm = 1.0 / self.cd_mean_nm
        self.unit = {s: self.sd[s] for s in self.sensors}
        self.unit |= {"y": nm, "cd": nm, "reading": nm}
        self.after_clean = int(cfg["after_clean_wafers"]) if roles["after_clean"] else 0
        if self.after_clean:
            curve = tables[roles["after_clean"]].frame.sort_values("order")
            self.curves = [
                f["offset"].to_numpy(float) for _, f in curve.groupby("group")
            ]
        dep = tables[roles["dep"]]
        self.dep_cols: list[str] = dep.extra["values"]
        self.dep = dep.frame[self.dep_cols].to_numpy(float)
        maps = tables[roles["maps"]]
        self.area = maps.extra["area"]
        self.maps = {
            str(k): maps.extra["masks"][
                np.flatnonzero(maps.frame["label"].to_numpy() == k)
            ]
            for k in maps.frame["label"].unique()
        }
        self.failed = {
            k: v.sum(axis=(1, 2)) / self.area.sum() for k, v in self.maps.items()
        }
        sort = tables[roles["sort"]]
        self.sort_cols: list[str] = sort.extra["values"]
        self.params = sort.frame[self.sort_cols].to_numpy(float)
        self.jitter = float(cfg["reuse_jitter_sd"])

    def restart(self, rng: np.random.Generator) -> list:
        """A chamber's cursor after a clean: [source chamber, position, curve]."""
        group = str(rng.choice(sorted(self.seq)))
        curve = int(rng.integers(len(self.curves))) if self.after_clean else -1
        return [group, int(rng.choice(self.starts[group])), curve]

    def etch(
        self, cursor: list, wsc: int, rng: np.random.Generator
    ) -> dict[str, float]:
        """The next etch row of a chamber (advances its cursor), with jitter added."""
        sensors, y = self.seq[cursor[0]]
        i = cursor[1] % len(y)
        cursor[1] += 1
        out = {
            s: sensors[i, j] + rng.normal(0, self.jitter * self.sd[s])
            for j, s in enumerate(self.sensors)
        }
        value = y[i]
        if wsc < self.after_clean and cursor[2] >= 0:  # added, not in its place
            lot = self.curves[cursor[2]]
            value += lot[min(wsc, len(lot) - 1)]
        out["y"] = float(value + rng.normal(0, self.jitter * self.sd["y"]))
        return out

    def map(
        self, pattern: str, rng: np.random.Generator, min_failed: float = 0.0
    ) -> np.ndarray:
        """A defect map of ``pattern`` with at least ``min_failed`` failed dies."""
        pick = np.flatnonzero(self.failed[pattern] >= min_failed)
        pick = pick if len(pick) else np.arange(len(self.maps[pattern]))
        return self.maps[pattern][int(rng.choice(pick))]
