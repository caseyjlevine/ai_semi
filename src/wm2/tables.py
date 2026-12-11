"""Released tables as WM2 reads them: plain DataFrames by source, cut by time.

A local copy of the old ``ai_semi.tools.data.Released`` (its ``table`` and ``cut``,
without the wafer-table cache WM2 never used), so WM2 imports nothing of the fab
code. A caller hands WM2 ``{source: DataFrame}``; :data:`COLUMNS` lists what each
source must hold, and :func:`check_tables` checks it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# The released sources WM2 reads and the columns it needs from each, found by
# dropping each column in turn. Every row needs ``known_at_h`` (hours):
# WM2 sees a row only once it is known. IDs are strings; times are hours.
COLUMNS: dict[str, tuple[str, ...]] = {
    # One row per lot step. step "start" (product, supplier, track_in_h = the lot's
    # start), "dep" (tool_id = dep tool, chamber_id = the same), "etch" (tool_id =
    # etch tool, chamber_id = its chamber); other steps are ignored. queue_wait_h is
    # the hours a lot waited before track-in (0 without queues).
    "lot_history": (
        "lot_id", "step", "tool_id", "chamber_id", "product", "supplier",
        "track_in_h", "move_out_h", "queue_wait_h", "known_at_h",
    ),
    # One row per etched wafer, plus every column ending in SENSOR_INPUT_SUFFIX (the
    # trace summaries, model inputs). wafer_uid is "<lot_id>.<slot>" (slot from 1).
    "sensor": (
        "wafer_uid", "lot_id", "slot", "tool_id", "chamber_id", "product", "end_h",
        "known_at_h",
    ),
    # One row per exposed wafer (optional in pre-litho fixtures; scanner_id names the
    # scanner, plus optional *_mean exposure summaries and end_h).
    "litho": ("wafer_uid", "lot_id", "scanner_id", "known_at_h"),
    # One row per measured wafer. kind "etch_depth" (µm), "film" (µm, after dep:
    # without film WM2 has no reference and never fits) and "adi_cd" (µm, after litho);
    # other kinds are ignored.
    # requested: bool, a reading an engineer asked for (kept out of the lot targets).
    "metrology": (
        "wafer_uid", "lot_id", "kind", "metrology_tool_id", "requested",
        "measured_h", "mean_um", "known_at_h",
    ),
    # One row per inspected wafer. map_packed: np.packbits of a 32 x 32 bool map of
    # failed dies, row-major (128 bytes).
    "defect": ("wafer_uid", "defect_count", "map_packed", "known_at_h"),
    # One row per sorted wafer. die_yield: fraction; pass: bool.
    "sort": ("wafer_uid", "lot_id", "die_yield", "pass", "known_at_h"),
    # One row per maintenance event. chamber_id holds the entity (a chamber, or a dep
    # tool's own ID). kind: hold, engineer_hold, reroute, wet_clean, pm, repair; an
    # open hold or reroute (end_h NaN) is closed by a later hold_end or reroute_end.
    "maintenance": ("tool_id", "chamber_id", "kind", "start_h", "end_h", "known_at_h"),
}  # fmt: skip
SENSOR_INPUT_SUFFIX = "_mean"
SOURCES = tuple(COLUMNS)


def check_tables(tables: dict[str, pd.DataFrame]) -> None:
    """Raise if a released source lacks a column WM2 needs (a source not yet released,
    or still empty, is fine).

    Raises:
        ValueError: Naming the source and its missing columns.
    """
    for source, frame in tables.items():
        if source not in COLUMNS or frame.empty:
            continue
        missing = [c for c in COLUMNS[source] if c not in frame.columns]
        if source == "sensor" and not any(
            str(c).endswith(SENSOR_INPUT_SUFFIX) for c in frame.columns
        ):
            missing.append(f"*{SENSOR_INPUT_SUFFIX}")
        if missing:
            raise ValueError(f"{source} lacks columns WM2 needs: {missing}")


@dataclass
class Released:
    """Released rows as DataFrames, with the time bounds they were cut to.

    Attributes:
        tables: Source -> DataFrame.
        since_h: Exclusive lower bound on ``known_at_h``, hours.
        as_of_h: Inclusive upper bound on ``known_at_h``, hours.
    """

    tables: dict[str, pd.DataFrame]
    since_h: float = -math.inf
    as_of_h: float = math.inf

    def table(self, source: str) -> pd.DataFrame:
        """One source, empty if nothing was released."""
        return self.tables.get(source, pd.DataFrame())

    def cut(self, since_h: float = -math.inf, as_of_h: float = math.inf) -> Released:
        """A narrower view: rows with ``since_h < known_at_h <= as_of_h`` (bounds
        can only shrink)."""
        lo, hi = max(since_h, self.since_h), min(as_of_h, self.as_of_h)
        out = {}
        for source, frame in self.tables.items():
            if len(frame) and "known_at_h" in frame:
                keep = (frame["known_at_h"] > lo) & (frame["known_at_h"] <= hi)
                out[source] = frame[keep]
            else:
                out[source] = frame
        return Released(out, lo, hi)

    @classmethod
    def from_parquet(cls, folder: Path) -> Released:
        """Load one episode's released Parquet files (the sources WM2 reads)."""
        tables = {}
        for source in SOURCES:
            path = Path(folder) / f"{source}.parquet"
            if path.exists():
                tables[source] = pd.read_parquet(path)
        return cls(tables)
