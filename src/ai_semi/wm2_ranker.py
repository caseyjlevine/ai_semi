"""WM2Ranker: the bridge to the standalone WM2 package (``src/wm2``).

Every step it updates its released tables (or shares ``AgentTeam``'s), refits
``wm2.WM2Online`` at most once a day, ranks ``dep_tool``, ``etch_chamber``, ``scanner``
and ``metrology_tool`` leads by WM2's predicted wafers saved, compares ``hold`` against
``reroute`` and ``wet_clean``, guides ``request_metrology`` by 5-member ensemble
disagreement, and serves the agents' ``world_model`` tool and wake brief.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import pandas as pd

from ai_semi.config import load
from ai_semi.methods.helpers import pick_wafers
from ai_semi.rankers import ThroughputRanker, reorder
from ai_semi.released import ReleasedTables
from ai_semi.types import SOURCES, Request, Row
from ai_semi.wm2_helpers import (
    MODELLED,
    choose_mitigation,
    cleanable_requests,
    infer_entity_type,
    known_entities,
    link_specs,
    select_metrology_chamber,
    select_metrology_wafers,
)

__all__ = ["MODELLED", "WM2Ranker", "infer_entity_type", "known_entities"]


class WM2Ranker(ThroughputRanker):
    """Ranks fab leads by WM2's counterfactual wafers saved and serves agent queries.

    Args:
        cfg: ``[ranker]``; WM2's settings are ``[ranker.wm2]``; ``fab`` is ``fab.toml``.
        wafers_per_lot: Wafers in a lot.
    """

    name = "wm2"
    runtime = ("model", "_shared")

    def __init__(self, cfg: dict[str, Any], wafers_per_lot: int = 25) -> None:
        super().__init__(cfg, wafers_per_lot)
        self.wcfg = cfg.get("wm2") or load("run")["ranker"]["wm2"]
        self.fab = cfg.get("fab") or load("fab")
        self.tables, self.model = ReleasedTables(), None
        self._shared, self._seeded = False, False

    def state(self) -> dict[str, Any]:
        """Bookkeeping, history and WM2's carried state (``WM2Online.state``)."""
        out = super().state()
        out.pop("_seeded", None)
        if self.model is not None:
            out["wm2"] = copy.deepcopy((self.model.fab, self.model.state()))
        return out

    def load(self, state: dict[str, Any]) -> None:
        """Load carried state from WM2Ranker, ThroughputRanker or a recorded WM1 run."""
        wcfg, fab = self.wcfg, self.fab
        saved = state.get("wm2")
        keep = {k: state[k] for k in ("moves", "tables") if k in state}
        super().load(keep)
        self.wcfg, self.fab, self._shared = wcfg, fab, False
        self._seeded = saved is None and self.tables.now_h() > 0.0
        if saved is not None:
            from wm2 import WM2Online

            self.model = WM2Online.from_state(*saved)
            link_specs(
                self.model, self.tables, self.fab, self.wcfg["min_link_readings"]
            )
        else:
            self.model = None

    def share_tables(self, tables: ReleasedTables) -> None:
        """Share ``AgentTeam``'s live ``ReleasedTables`` to avoid duplicate copies."""
        if tables.now_h() >= self.tables.now_h():
            self.tables, self._shared = tables, True
            if self.model is None and tables.now_h() > 0.0:
                self._seeded = True

    def seed_tables(self, tables: ReleasedTables | None) -> None:
        """Seed ``tables`` when continuing an earlier non-WM2 segment."""
        if tables is not None and tables.now_h() > self.tables.now_h():
            self.tables = copy.deepcopy(tables)
        if self.model is None and self.tables.now_h() > 0.0:
            self._seeded = True

    def ensure_ready(self, now_h: float):
        """Refit WM2 when due (at most once per ``refit_every_h`` across callers)."""
        model = self._model()
        if model.chain.due(now_h):
            entry = model.update(self._frames(), now_h)
            if entry is not None:
                fields = ("status", "seconds", "steps", "n_sorted_lots")
                self.log("wm_fit", model="wm2", **{k: entry.get(k) for k in fields})
                link_specs(model, self.tables, self.fab, self.wcfg["min_link_readings"])
                if entry.get("status") == "fitted":
                    self._seeded = False
        return model

    def rank(self, now_h: float, requests: list[Request], rows: list[Row]) -> list:
        if not self._shared:
            self.tables.add(rows)
        ranked = super().rank(now_h, requests, rows)
        active = self.ctx is None or self.ctx.arm != "status_quo"
        if not requests and not (self._seeded and active):
            return ranked
        model = self.ensure_ready(now_h)
        if not model.fitted(now_h) or not requests:
            return ranked
        frames = self._frames()
        scored = [r for r in requests if r.entity_type in MODELLED]
        for r in scored:
            hrs = 4.0 if r.entity_type == "metrology_tool" else self.wcfg["inspect_h"]
            r.wafers_at_risk = model.wafers_at_risk(
                frames, now_h, r.entity_id, r.entity_type, hrs
            )
        return reorder(ranked, scored)

    def inspect_entity(
        self, now_h: float, entity_id: str, entity_type: str = ""
    ) -> dict[str, Any]:
        """Counterfactuals, uncertainty, pending-lot risk and stage blame."""
        kind = entity_type or infer_entity_type(self.tables, entity_id)
        model = self.ensure_ready(now_h)
        if not model.fitted(now_h):
            return {"fitted": False, "entity_type": kind}
        info = model.inspect_entity(
            self._frames(), now_h, entity_id, kind, self.wcfg["inspect_h"]
        )
        return info | {"entity_id": entity_id, "entity_type": kind}

    def brief_summary(self, now_h: float, trips: list[dict]) -> dict[str, Any]:
        """Compact WM2 fields for ``AgentTeam._wake``."""
        model = self.ensure_ready(now_h)
        if not model.fitted(now_h):
            return {}
        frames, insp_h = self._frames(), self.wcfg["inspect_h"]
        line_sum = model.summary(frames, now_h, insp_h)
        trip_info = {}
        for t in trips[:5]:
            eid = str(t.get("entity_id", ""))
            kind = infer_entity_type(self.tables, eid)
            if eid and kind:
                d = model.inspect_entity(frames, now_h, eid, kind, insp_h)
                if d.get("covered"):
                    b = d["blame"]
                    trip_info[eid] = {
                        "wafers_at_risk": d["wafers_at_risk"],
                        "out_of_spec_prob": d["out_of_spec_prob"],
                        "spread": d["spread"],
                        "blame": max(b, key=b.get),
                    }
        keep = ("top_risk", "pending_fail", "gauge_bias")
        return {"trips": trip_info} | {k: line_sum[k] for k in keep if line_sum.get(k)}

    def best_mitigation(
        self, now_h: float, r: Request, inspect_h: float, wafer: float, tool_h: float
    ) -> str:
        """Choose ``none``, ``hold`` or ``reroute`` during an inspection of ``r``."""
        frames = self._frames() if (self.model and self.model.fitted(now_h)) else {}
        return choose_mitigation(self.model, frames, now_h, r, inspect_h, wafer, tool_h)

    def protective_requests(
        self, now_h: float, blocked: dict[str, float], wafer: float, tool_h: float
    ) -> list[Request]:
        """Suggest ``wet_clean`` on a recently-cleared chamber with cleanable drift."""
        if self.model is None or not self.model.fitted(now_h) or not blocked:
            return []
        clean_h = float(self.fab["maintenance"]["wet_clean_duration_h"])
        return cleanable_requests(
            self.model,
            self.tables,
            self._frames(),
            now_h,
            blocked,
            clean_h,
            wafer,
            tool_h,
        )

    def pick_metrology_chamber(self, now_h: float, sensor: pd.DataFrame) -> str:
        """Select the etch chamber with highest WM2 uncertainty x recent wafer rate."""
        model = self.ensure_ready(now_h)
        frames = self._frames() if model.fitted(now_h) else {}
        return select_metrology_chamber(
            model, self.tables, frames, now_h, sensor, self.wcfg["inspect_h"]
        )

    def pick_metrology_wafers(
        self,
        now_h: float,
        chamber: str,
        sensor: pd.DataFrame,
        recent: pd.DataFrame,
        k: int,
    ) -> list[str]:
        """Pick ``k`` recent wafers combining WM2 ensemble disagreement and GP-EI."""
        model = self.ensure_ready(now_h)
        if not model.fitted(now_h):
            return pick_wafers(sensor, self.tables.depth(), recent, k)
        return select_metrology_wafers(
            model, self.tables, self._frames(), now_h, chamber, sensor, recent, k
        )

    def _frames(self) -> dict[str, pd.DataFrame]:
        from wm2 import COLUMNS

        out = {s: self.tables.table(s) for s in SOURCES}
        return {
            s: pd.DataFrame(columns=COLUMNS.get(s, ())) if f.empty else f
            for s, f in out.items()
        }

    def _model(self):
        if self.model is None:
            from wm2 import FabConstants, WM2Online
            from wm2.api import load_model_config
            from wm2.wm2_online import OnlineConfig

            m, w = self.fab["maintenance"], self.wcfg
            fab = FabConstants(
                m["wet_clean_duration_h"], m["repair_duration_h"], w["horizon_h"],
                w["max_drain_h"], w["loss_start_prob"], w["min_sorted_lots"],
            )  # fmt: skip
            model = dataclasses.replace(load_model_config(), **w["model"])
            online = dataclasses.replace(OnlineConfig.load(), **w["online"])
            self.model = WM2Online(fab, model, online)
        return self.model
