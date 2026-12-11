"""DataMask: hide whole sources or single columns from a method."""

from __future__ import annotations

from ai_semi.types import SOURCES, Row

# Never hidden: IDs, times and the engineer's verdicts (methods need them to act).
PROTECTED = {
    "wafer_uid", "lot_id", "chamber_id", "tool_id", "scanner_id", "metrology_tool_id",
    "kind", "verdict", "request_id", "step", "product", "supplier", "slot",
    "known_at_h", "end_h", "start_h", "measured_h", "move_out_h", "track_in_h",
}  # fmt: skip


class DataMask:
    """Drops hidden sources and columns from rows before a method sees them.

    Args:
        hide: Source names (``"sensor"``) or ``"source.column"`` entries.

    Raises:
        ValueError: An unknown source, the maintenance source, or a protected column.
    """

    def __init__(self, hide: list[str]) -> None:
        self.sources = {h for h in hide if "." not in h}
        pairs = [h.split(".", 1) for h in hide if "." in h]
        self.columns = {(s, c) for s, c in pairs}
        bad = [s for s in self.sources | {s for s, _ in pairs} if s not in SOURCES]
        bad += ["maintenance"] if "maintenance" in self.sources else []
        bad += [c for _, c in pairs if c in PROTECTED]
        if bad:
            raise ValueError(f"cannot hide {bad}: unknown source, verdicts or IDs")

    def apply(self, rows: list[Row]) -> list[Row]:
        """The rows a method may see."""
        out = []
        for row in rows:
            if row.source in self.sources:
                continue
            drop = {c for s, c in self.columns if s == row.source}
            values = {k: v for k, v in row.values.items() if k not in drop}
            out.append(Row(row.source, row.known_at_h, values) if drop else row)
        return out
