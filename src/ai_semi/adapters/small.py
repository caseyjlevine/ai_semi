"""Smaller dataset adapters: BOSCH, WM-811K masks, SECOM, and synthetic wafer sort."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ai_semi.config import DATA_DIR, fitted, keyed
from ai_semi.interfaces import Adapter
from ai_semi.methods.helpers import MAP_SIZE, decode_wafer_map  # noqa: F401 (re-export)
from ai_semi.types import Table


def die_area(size: int = MAP_SIZE) -> np.ndarray:
    """Dies inside the wafer edge (radius 0.95 of the map)."""
    centres = (np.arange(size) + 0.5) / size * 2.0 - 1.0
    return np.hypot(*np.meshgrid(centres, centres)) <= 0.95


def pack_map(mask: np.ndarray) -> bytes:
    """A failed-die map as ``np.packbits`` bytes, row-major (128 bytes at 32 x 32)."""
    return np.packbits(mask.astype(bool).ravel()).tobytes()


class BoschAdapter(Adapter):
    """BOSCH etch depth after a conditioning clean (Sayyed et al., Zenodo 17122442).

    Each lot runs straight after a clean, so the wafer number is the position after the
    clean (``order``). ``offset`` is the wafer's mean Si etch depth as a fraction off
    its own lot's wafers 8-10, the post-clean curve (grouped by lot,
    kept a depth fraction). Lot 7 stops at wafer 5, so it has no reference and is left
    out; so is the one wafer with no lot.
    """

    name = "bosch"

    def load(self, cfg: dict[str, Any]) -> Table:
        raw = pd.read_csv(DATA_DIR / cfg["file"]).dropna(subset=["lot_number"])
        wafers = raw.groupby(["lot_number", "wafer_number"], as_index=False)[
            "si_etch"
        ].mean()
        settled = wafers[wafers["wafer_number"].between(8, 10)]
        reference = settled.groupby("lot_number")["si_etch"].mean()
        wafers = wafers[wafers["lot_number"].isin(reference.index)]
        frame = pd.DataFrame(
            {
                "dataset": "bosch",
                "kind": "after_clean",
                "group": wafers["lot_number"].astype(int),
                "order": wafers["wafer_number"].astype(int) - 1,
                "label": np.nan,
                "offset": wafers["si_etch"] / wafers["lot_number"].map(reference) - 1,
            }
        )
        source = {"source": "Zenodo 10.5281/zenodo.17122442"}
        return Table("bosch", frame.reset_index(drop=True), source)


class Wm811kAdapter(Adapter):
    """WM-811K failed-die masks by pattern class (fitted library, 32 x 32 maps)."""

    name = "wm811k"

    def load(self, cfg: dict[str, Any]) -> Table:
        raw = np.load(fitted(cfg["stem"], f"{cfg['stem']}.npz"))
        size = int(raw["size"])
        masks = np.unpackbits(raw["masks"], axis=1)[:, : size * size]
        masks = masks.reshape(-1, size, size).astype(bool) & die_area(size)
        frame = pd.DataFrame(
            {
                "dataset": "wm811k",
                "kind": "map",
                "group": raw["pools"],
                "order": np.arange(len(masks)),
                "label": raw["labels"],
                "failed_frac": masks.sum(axis=(1, 2)) / die_area(size).sum(),
            }
        )
        provenance = {"source": "WM-811K (MIR lab), fitted pattern library"}
        return Table(
            "wm811k", frame, provenance, {"masks": masks, "area": die_area(size)}
        )


class SecomAdapter(Adapter):
    """SECOM (UCI, CC BY 4.0): the least-missing features, in time order, z-scored."""

    name = "secom"

    def load(self, cfg: dict[str, Any]) -> Table:
        folder = DATA_DIR / cfg["dir"]
        data = pd.read_csv(folder / "secom.data", sep=" ", header=None)
        labels = pd.read_csv(folder / "secom_labels.data", sep=" ", header=None)
        spread = data.std()
        usable = data.columns[(spread > 0) & data.notna().all()]
        keep = data[usable].isna().mean().sort_values().index[: cfg["features"]]
        values = data[keep].fillna(data[keep].median())
        values = (values - values.mean()) / values.std()
        values.columns = [f"secom_f{c:03d}_mean" for c in keep]
        times = pd.to_datetime(labels[1], dayfirst=True)
        frame = values.assign(
            dataset="secom",
            kind="dep",
            group="secom",
            order=times.rank(method="first").astype(int),
            label=labels[0],
        ).sort_values("order")
        frame, extra = frame.reset_index(drop=True), {"values": list(values.columns)}
        return Table("secom", frame, {"source": "UCI SECOM"}, extra)


class WaferSortAdapter(Adapter):
    """SYNTHETIC wafer-sort parametrics (no public data; illustrative values)."""

    name = "wafer_sort"

    def load(self, cfg: dict[str, Any]) -> Table:
        rng = keyed(0, "wafer_sort")
        n = int(cfg["rows"])
        frame = pd.DataFrame(
            {
                "dataset": "wafer_sort",
                "kind": "parametric",
                "group": "synthetic",
                "order": np.arange(n),
                "label": np.nan,
                "vt_mv": rng.normal(*cfg["vt_mv"], n),
                "leak_log": rng.normal(*cfg["leak_log"], n),
            }
        )
        extra = {"values": ["vt_mv", "leak_log"]}
        return Table("wafer_sort", frame, {"source": "synthetic generator"}, extra)
