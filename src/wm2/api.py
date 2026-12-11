"""WM2's entry point for a run: refit on the released tables as they grow, and
predict the wafers an action on one entity saves.

    wm2 = WM2Online(FabConstants(clean_h=6.0, repair_h=8.0))
    wm2.update(tables, now_h)  # refits when one is due (daily, warm-started)
    wm2.wafers_at_risk(tables, now_h, "C3-A", "etch_chamber", inspect_h=2.0)

``tables`` maps a source name to its released DataFrame; :data:`wm2.tables.COLUMNS`
lists the sources and columns WM2 reads. Predictions follow E4's deployed WM2
(:mod:`wm2.wm2_e4`): the flow heuristic before the first fit; after it, before the
switch (``min_sorted_lots`` lots sorted), the depth/CD heads through the fab's spec
when ``depth_link`` / ``cd_link`` are given, else the flow heuristic; after the switch
the learned fail head (plus ``cd_link`` on scanners, and gauge-bias attribution on
``metrology_tool``).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from wm2.tables import Released, check_tables
from wm2.wm2_e4 import SwitchLog
from wm2.wm2_gate import flow_predictor
from wm2.wm2_gauge import estimate_gauge_bias, gauge_wafers_lost
from wm2.wm2_model import WM2Config
from wm2.wm2_online import (
    WM2_MODEL_CONFIG,
    OnlineConfig,
    OnlineWM2,
    grow_refs,
    wm2_predictor,
)

# Lead entity type -> WM2's node type. Metrology tools use gauge-bias attribution.
ENTITY_TYPES = {
    "etch_chamber": "etch",
    "etch": "etch",
    "dep_tool": "dep",
    "dep": "dep",
    "scanner": "litho",
    "litho": "litho",
}
GAUGE_TYPES = ("metrology_tool", "met", "gauge")


@dataclass(frozen=True)
class FabConstants:
    """The fab constants WM2's predictions use (the old E4 settings).

    Attributes:
        clean_h: Wet-clean duration, hours.
        repair_h: Repair duration after a positive inspection, hours.
        horizon_h: Cohort window after the decision, hours.
        max_drain_h: Longest drain after the cohort window, hours.
        loss_start_prob: Excess per-wafer fail probability that counts as out of spec.
        min_sorted_lots: Sorted lots before the learned fail head is used.
        depth_link: Product family -> |depth deviation| threshold, or ``None``.
        cd_link: Product family -> |ADI CD deviation| threshold, or ``None``.
    """

    clean_h: float
    repair_h: float
    horizon_h: float = 144.0
    max_drain_h: float = 168.0
    loss_start_prob: float = 0.05
    min_sorted_lots: int = 50
    depth_link: dict[str, float] | None = None
    cd_link: dict[str, float] | None = None


class WM2Online:
    """WM2 learning during one run (or carried from an earlier one).

    Args:
        fab: Fab constants.
        model: Model hyperparameters (default ``configs/wm2_model.toml [model]``).
        online: In-run fitting settings (default its ``[online]`` table).
        start_h: Where the model starts on the run's timeline, hours.
    """

    def __init__(
        self,
        fab: FabConstants,
        model: WM2Config | None = None,
        online: OnlineConfig | None = None,
        start_h: float = 0.0,
    ) -> None:
        self.fab = fab
        self.chain = OnlineWM2(
            model or load_model_config(), online or OnlineConfig.load(), start_h
        )
        self.switch = SwitchLog(fab.min_sorted_lots)
        self.flow = flow_predictor(fab.horizon_h, fab.clean_h, fab.repair_h)
        self._cache: dict[tuple, Any] = {}
        self._pred_cache: dict[tuple, Any] = {}

    def update(self, tables: dict[str, pd.DataFrame], now_h: float) -> dict | None:
        """Refit on the data released by ``now_h`` if a refit is due."""
        if not self.chain.due(now_h):
            return None
        check_tables(tables)
        data = Released(tables)
        entry = self.chain.refit(data, now_h)
        if entry["status"] == "fitted":
            self.switch.decide(now_h, data.cut(as_of_h=now_h))
        return entry

    def fitted(self, now_h: float) -> bool:
        """Whether a fit made at or before ``now_h`` exists."""
        return self.chain.at(now_h) is not None

    def _gauge_lost(
        self,
        tables: dict[str, pd.DataFrame],
        now_h: float,
        entity_id: str,
        kind: str,
        hours: float,
    ) -> float:
        data = Released(tables).cut(as_of_h=now_h)
        fit = self.chain.at(now_h)
        refs = fit.refs if fit is not None else grow_refs(data, None, 5)
        if refs is None:
            return 0.0
        biases = estimate_gauge_bias(data, refs, now_h)
        thr = (
            float(np.mean(list(self.fab.depth_link.values())))
            if self.fab.depth_link
            else None
        )
        return gauge_wafers_lost(
            biases, entity_id, kind, hours, self.fab.horizon_h, self.fab.repair_h, thr
        )

    def wafers_lost(
        self,
        tables: dict[str, pd.DataFrame],
        now_h: float,
        entity_id: str,
        entity_type: str,
        kind: str,
        hours: float = 0.0,
    ) -> float:
        """Expected cohort wafers lost under ``kind`` on the entity at ``now_h``."""
        if entity_type in GAUGE_TYPES:
            return self._gauge_lost(tables, now_h, entity_id, kind, hours)
        node_type = ENTITY_TYPES.get(entity_type)
        if node_type is None:
            return 0.0
        data = Released(tables).cut(as_of_h=now_h)
        spec = SimpleNamespace(kind=kind, hours=float(hours))
        model = self._predictor(data, now_h)
        return float(model(data, now_h, entity_id, node_type, spec)["wafers_lost"])

    def wafers_at_risk(
        self,
        tables: dict[str, pd.DataFrame],
        now_h: float,
        entity_id: str,
        entity_type: str,
        inspect_h: float,
    ) -> float:
        """Wafers saved by inspecting the entity now (and repairing it if faulty)."""
        nothing = self.wafers_lost(tables, now_h, entity_id, entity_type, "none")
        acting = self.wafers_lost(
            tables, now_h, entity_id, entity_type, "inspect_repair", inspect_h
        )
        return max(nothing - acting, 0.0)

    def _wm2_obj(self, data: Released, now_h: float):
        """Cached :class:`~wm2.wm2_predict.WM2Predictor` at ``now_h`` (or ``None``)."""
        fit = self.chain.at(now_h)
        if fit is None:
            return None
        on = self.switch.on_at(now_h)
        if not on and self.fab.depth_link is None and self.fab.cd_link is None:
            return None
        key = (
            fit.fitted_at_h,
            on,
            round(now_h, 6),
            bool(self.fab.depth_link),
            bool(self.fab.cd_link),
        )
        if key not in self._pred_cache:
            self._pred_cache = {}
            self._pred_cache[key] = wm2_predictor(
                fit,
                data,
                now_h,
                horizon_h=self.fab.horizon_h,
                max_drain_h=self.fab.max_drain_h,
                clean_h=self.fab.clean_h,
                repair_h=self.fab.repair_h,
                loss_start_prob=self.fab.loss_start_prob,
                depth_link=None if on else self.fab.depth_link,
                cd_link=self.fab.cd_link,
            )
        return self._pred_cache[key]

    def _predictor(self, data: Released, now_h: float):
        """E4's deployed WM2 at ``now_h`` (one predictor per fit, switch and time)."""
        obj = self._wm2_obj(data, now_h)
        if obj is None:
            return self.flow
        fit = self.chain.at(now_h)
        assert fit is not None
        on = self.switch.on_at(now_h)
        key = (
            fit.fitted_at_h,
            on,
            round(now_h, 6),
            bool(self.fab.depth_link),
            bool(self.fab.cd_link),
        )
        if key not in self._cache:
            self._cache = {key: obj.intervention_predictor()}
        return self._cache[key]

    def inspect_entity(
        self,
        tables: dict[str, pd.DataFrame],
        now_h: float,
        entity_id: str,
        entity_type: str,
        inspect_h: float,
        gauge_study_h: float = 4.0,
    ) -> dict[str, Any]:
        """Rich counterfactual, uncertainty, pending-lot and stage-blame query."""
        data = Released(tables).cut(as_of_h=now_h)
        obj = self._wm2_obj(data, now_h)
        if obj is None:
            return {"fitted": False}
        fit = self.chain.at(now_h)
        assert fit is not None
        if entity_type in GAUGE_TYPES:
            info = obj.gauge_biases.get(entity_id)
            at_risk = self.wafers_at_risk(
                tables, now_h, entity_id, entity_type, gauge_study_h
            )
            bias = float(info["bias_dev"]) if info else 0.0
            return {
                "fitted": True,
                "covered": True,
                "fitted_at_h": fit.fitted_at_h,
                "wafers_at_risk": round(at_risk, 2),
                "out_of_spec_prob": 1.0 if abs(bias) > 0 else 0.0,
                "hold_saved": 0.0,
                "reroute_2h_saved": 0.0,
                "reroute_12h_saved": 0.0,
                "wet_clean_saved": 0.0,
                "spread": 0.0,
                "prob_spread": 0.0,
                "n_pending": 0,
                "mean_p_fail": 0.0,
                "max_p_fail": 0.0,
                "top_lot": "",
                "blame": {
                    "dep": 0.0,
                    "litho": 0.0,
                    "etch": 0.0,
                    "gauge": 1.0 if abs(bias) > 0 else 0.0,
                },
                "note": (
                    f"gauge bias={bias:+.4f} across {info['n_upstream']} upstream tools"
                    if info
                    else "no cross-tool gauge bias detected"
                ),
            }
        node_type = ENTITY_TYPES.get(entity_type)
        if node_type is None:
            return {"fitted": True, "covered": False, "fitted_at_h": fit.fitted_at_h}
        out = obj.diagnose_entity(now_h, entity_id, node_type, inspect_h)
        return out | {"fitted_at_h": fit.fitted_at_h}

    def summary(
        self, tables: dict[str, pd.DataFrame], now_h: float, inspect_h: float
    ) -> dict[str, Any]:
        """Line-wide WM2 summary for agent wake briefs and chamber selection."""
        data = Released(tables).cut(as_of_h=now_h)
        obj = self._wm2_obj(data, now_h)
        if obj is None:
            return {}
        return obj.line_summary(now_h, inspect_h)

    def wafer_uncertainty(
        self,
        tables: dict[str, pd.DataFrame],
        now_h: float,
        chamber_id: str,
        recent_wafers: pd.DataFrame,
    ) -> np.ndarray:
        """Per-wafer ensemble disagreement scores on ``recent_wafers``."""
        data = Released(tables).cut(as_of_h=now_h)
        obj = self._wm2_obj(data, now_h)
        if obj is None:
            return np.zeros(len(recent_wafers))
        return obj.wafer_uncertainty(now_h, chamber_id, recent_wafers)

    # ------------------------------------------------------- carried state
    def state(self) -> dict[str, Any]:
        """What a later run needs to continue (``learning_start = carried``)."""
        return {"chain": self.chain.state(), "switch": list(self.switch.rows)}

    @classmethod
    def from_state(cls, fab: FabConstants, state: dict[str, Any]) -> WM2Online:
        """Inverse of :meth:`state`."""
        out = cls(fab)
        out.chain = OnlineWM2.from_state(state["chain"])
        out.switch.rows = list(state["switch"])
        return out


def load_model_config() -> WM2Config:
    """The ``[model]`` table of ``configs/wm2_model.toml``."""
    with WM2_MODEL_CONFIG.open("rb") as handle:
        return WM2Config(**tomllib.load(handle)["model"])


def load_tables(folder: Any) -> dict[str, pd.DataFrame]:
    """One episode's released Parquet files as ``{source: DataFrame}``."""
    return Released.from_parquet(folder).tables
