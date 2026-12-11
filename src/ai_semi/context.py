"""The run's context and its one event log (plus the released-row log)."""

from __future__ import annotations

import gzip
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_semi import saves

MAX_EVENT_CHARS = 8000
REQUIRED = ("t_h", "arm", "source", "kind", "data")


def plain(value: Any) -> Any:
    """JSON-ready copy: NaN and infinities become None, numpy scalars become Python,
    bytes (packed maps) become hex."""
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [plain(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, str | bytes):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class EventLog:
    """One JSON line per event: ``t_h``, ``arm``, ``source``, ``kind``, ``wall_utc`` and
    ``data`` (the payload; nested, since some payloads have their own ``kind``). Also
    appends released rows to ``rows.jsonl.gz``.

    Args:
        folder: Where ``events.jsonl`` is created exclusively (never overwritten);
            None keeps everything in memory (tests).
    """

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = Path(folder) if folder else None
        self.events: list[dict[str, Any]] = []
        self.row_count = 0
        self._out = self._rows = None
        if self.folder:
            self.folder.mkdir(parents=True, exist_ok=True)
            out = self.folder / "events.jsonl"
            self._out = out.open("x", buffering=1, encoding="utf-8")

    def write(self, event: dict[str, Any]) -> None:
        """Append one event after checking its fields and size."""
        event = plain(event)
        line = json.dumps(event, allow_nan=False, ensure_ascii=False)
        missing = [k for k in REQUIRED if k not in event]
        if missing or len(line) > MAX_EVENT_CHARS:
            kind = event.get("kind")
            raise ValueError(
                f"bad event {kind!r}: missing {missing}, {len(line)} chars"
            )
        self.events.append(event)
        if self._out:
            self._out.write(line + "\n")

    def rows(self, arm: str, rows: list) -> None:
        """Append released rows (``Row`` objects) for the page's data cards."""
        lines = []
        for row in rows:
            record = {"arm": arm, "source": row.source, "known_at_h": row.known_at_h}
            lines.append(json.dumps(plain(record | row.values), allow_nan=False) + "\n")
        self.carry_rows(lines)

    def carry_rows(self, lines: list[str]) -> None:
        """Append rows already written as lines (a stopped job's, on its resume)."""
        self.row_count += len(lines)
        if not self.folder or not lines:
            return
        if self._rows is None:
            self._rows = gzip.open(self.folder / "rows.jsonl.gz", "xt")
        self._rows.writelines(lines)

    def saved(self, tmp: Path) -> None:
        """An arm's day save is prepared: with everything before it on disk (the rows'
        gzip flushed to a readable point), make it whole."""
        for handle in (self._out, self._rows):
            if handle is not None:
                handle.flush()
        saves.publish(tmp)

    def close(self) -> None:
        """Close the files (the rows file is complete only after this)."""
        for handle in (self._out, self._rows):
            if handle is not None:
                handle.close()
        self._out = self._rows = None

    @staticmethod
    def read(path: Path) -> list[dict[str, Any]]:
        """All events of a log file."""
        return [
            json.loads(line)
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line
        ]


class PipeEventLog:
    """Forwards one child arm's events and released rows over a pipe to ``EventLog``."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def write(self, event: dict[str, Any]) -> None:
        self._conn.send(("event", plain(event)))

    def rows(self, arm: str, rows: list) -> None:
        if rows:
            self._conn.send(("rows", arm, rows))

    def saved(self, tmp: Path) -> None:
        """The parent publishes the save once it has logged what came before it."""
        self._conn.send(("saved", str(tmp)))


class RunContext:
    """What the orchestrator hands every plug-in: the arm, the clock, logging, stores.

    Args:
        arm: The arm's name (its method).
        folder: The arm's run folder (stores live under it); None in tests.
        events: The run's event log.
        seed: The run's seed (keys the agents' per-call seeds).
    """

    def __init__(
        self,
        arm: str,
        folder: Path | None,
        events: EventLog | PipeEventLog,
        seed: int = 0,
    ) -> None:
        self.arm, self.folder, self.events, self.seed = arm, folder, events, seed
        self.now_h = 0.0
        self.n_events = self.n_rows = 0  # logged by this arm: a day save's counts

    def log(self, source: str, kind: str, /, **data: Any) -> None:
        """Write one event at the current fab time (and the wall clock)."""
        wall = datetime.now(UTC).isoformat(timespec="seconds")
        head = {"t_h": self.now_h, "arm": self.arm, "source": source, "kind": kind}
        self.events.write(head | {"wall_utc": wall, "data": data})
        self.n_events += 1

    def rows(self, rows: list) -> None:
        """Log this arm's released rows."""
        self.events.rows(self.arm, rows)
        self.n_rows += len(rows)

    def store(self, name: str) -> Path:
        """A persistent store's folder under the run folder."""
        if self.folder is None:
            raise ValueError(f"store {name!r} needs a run folder")
        path = Path(self.folder) / name
        path.mkdir(parents=True, exist_ok=True)
        return path
