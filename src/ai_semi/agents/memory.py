"""What the team keeps: the tool library, past cases and monitors.

The library and cases are append-only JSON-lines files in the arm's stores, and a run
may start from an earlier run's files (``library_from``, ``cases_from``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai_semi.methods.checker import Claim, Hypothesis
from ai_semi.methods.helpers import compare
from ai_semi.released import ReleasedTables
from ai_semi.types import FAULT_FOUND

Log = Callable[..., None]


class _Store:
    """An append-only JSON-lines file (memory only without a folder)."""

    def __init__(self, folder: Path | None, name: str, start_from: str | None) -> None:
        self.path = Path(folder) / name if folder else None
        self.records: list[dict[str, Any]] = []
        self.resumed = self.path is not None and self.path.exists()
        if self.resumed:  # a resumed arm's own file, carried to its save
            lines = self.path.read_text().splitlines()
            self.records = [json.loads(line) for line in lines if line]
            return
        if start_from and start_from != "none":
            if not Path(start_from).is_dir():
                raise ValueError(f"{name}: no store folder {start_from!r}")
            earlier = Path(start_from) / name  # absent: nothing was kept
            lines = earlier.read_text().splitlines() if earlier.exists() else []
            self.records = [json.loads(line) for line in lines if line]
        if self.path is not None and self.records:  # complete, so a run can continue
            with open(self.path, "x") as f:
                f.writelines(json.dumps(r) + "\n" for r in self.records)

    def append(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        if self.path is not None:
            with open(self.path, "a") as f:
                f.write(json.dumps(record) + "\n")


def used(records: list[dict], block: int, kinds: tuple[str, ...]) -> dict[str, int]:
    """The ids a block has given each kind so far ("code 3.2": 2), so a resumed block
    goes on counting."""
    out = dict.fromkeys(kinds, 0)
    for record in records:
        head, _, n = str(record.get("id", "")).rpartition(".")
        kind = head.split(" ")[0]
        if record.get("block") == block and kind in out and n.isdigit():
            out[kind] = max(out[kind], int(n))
    return out


class ToolLibrary(_Store):
    """Scripts whose claims ended in a repair become tools for every agent.

    Every claim is a script (or a plain column) plus an entity. On a "repaired"
    verdict, each accepted claim on that entity is promoted; a copy (same view, column
    and code) adds a confirmation instead of a new tool.
    """

    def __init__(self, folder: Path | None, start_from: str | None = None) -> None:
        super().__init__(folder, "library.jsonl", start_from)

    def entries(self) -> dict[str, dict[str, Any]]:
        """Tools by key, with confirmations and last use (h)."""
        out: dict[str, dict[str, Any]] = {}
        for r in self.records:
            if r["event"] == "promote" and r["key"] not in out:
                out[r["key"]] = r | {"confirmations": 0, "used_h": r["t_h"]}
            entry = out.get(r["key"])
            if entry is not None:
                entry["confirmations"] += r["event"] == "promote"
                entry["used_h"] = max(entry["used_h"], r["t_h"])
        return out

    def promote(self, claim: Claim, words: str, now_h: float, log: Log) -> None:
        """Add the claim's script (or confirm a copy) and log the promotion; a model
        claim's code is not a tool (its state is fitted to one snapshot)."""
        h = claim.hyp
        if h.state:
            return
        blob = json.dumps([h.view, h.column, h.entity_type, h.script])
        key = hashlib.blake2b(blob.encode(), digest_size=6).hexdigest()
        record = {"event": "promote", "key": key, "name": f"lib_{key}", "t_h": now_h}
        record |= {"description": words[:120], "view": h.view, "column": h.column}
        record |= {"entity_type": h.entity_type, "code": h.script}
        self.append(record | {"claim_id": claim.claim_id})
        count = self.entries()[key]["confirmations"]
        log(
            "library_promotion",
            script=record["name"],
            claim_id=claim.claim_id,
            code=h.script[:4000],
            confirmations=count,
        )

    def use(self, key: str, now_h: float) -> None:
        """Note a use (ranks recently used tools higher)."""
        self.append({"event": "use", "key": key, "t_h": now_h})

    def top(self, n: int) -> list[dict[str, Any]]:
        """The n most useful tools: most confirmations, then most recent use."""
        ranked = sorted(
            self.entries().values(), key=lambda e: (-e["confirmations"], -e["used_h"])
        )
        return ranked[:n]

    def code(self, name: str) -> str:
        """A promoted tool's code by name ("" if none or a plain column)."""
        return next(
            (e["code"] for e in self.entries().values() if e["name"] == name), ""
        )


class CaseMemory(_Store):
    """One case per engineer verdict on the team's claims; the nearest are recalled."""

    def __init__(self, folder: Path | None, start_from: str | None = None) -> None:
        super().__init__(folder, "cases.jsonl", start_from)

    def write(
        self, claim: Claim, verdict: str, now_h: float, wafers: int, log: Log
    ) -> None:
        """Remember a verdict: the claim's signature, evidence and cost."""
        h, zs = claim.hyp, [w["z"] for w in claim.windows if w["z"] is not None]
        case = {"entity_type": h.entity_type, "entity_id": h.entity_id, "view": h.view}
        case |= {"column": h.column, "direction": h.direction, "script": bool(h.script)}
        case |= {
            "effect_sd": max(zs, default=None),
            "e_value": claim.e_value,
            "verdict": verdict,
        }
        found = verdict == FAULT_FOUND  # nothing caught or lost on a wrong lead
        case |= {
            "hours_to_catch": now_h - h.since_h if found else None,
            "wafers_lost": wafers if found else 0,
            "t_h": now_h,
        }
        self.append(case)
        log(
            "case_write",
            claim_id=claim.claim_id,
            **{
                k: case[k]
                for k in ("entity_id", "verdict", "hours_to_catch", "wafers_lost")
            },
        )

    def recall(self, entity_type: str, view: str, column: str, k: int) -> list[str]:
        """Up to k past cases of the entity type, same statistic first, as lines."""
        same = [c for c in self.records if c["entity_type"] == entity_type]
        same.sort(key=lambda c: ((c["view"], c["column"]) != (view, column), -c["t_h"]))
        return [
            f"{c['entity_id']} {c['column']} {'up' if c['direction'] > 0 else 'down'}"
            f" (z {c['effect_sd']}): {c['verdict']}"
            + (
                f" after {c['hours_to_catch']:.0f} h, {c['wafers_lost']} wafers"
                if c["hours_to_catch"] is not None
                else ""
            )
            for c in same[:k]
        ]


@dataclass
class Monitor:
    """A confirmed claim's statistic, watched on its entity and the sisters."""

    monitor_id: int
    hyp: Hypothesis
    entity_ids: list[str]
    last_trip_h: float = -1e9


class Monitors:
    """Monitors built from confirmed leads; a trip opens a claim for the checker.

    Args:
        cfg: ``agents.toml [monitors]`` (``z``, ``window_h``, ``every_h``).
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg, self.items, self.next_h = cfg, [], 0.0

    def build(
        self, claim: Claim, sisters: list[str], request_id: Any, log: Log
    ) -> None:
        """Watch the claim's statistic on its entity and sisters."""
        ids = [claim.hyp.entity_id, *[s for s in sisters if s != claim.hyp.entity_id]]
        monitor = Monitor(len(self.items) + 1, claim.hyp, ids)
        self.items.append(monitor)
        log(
            "monitor_built",
            monitor_id=monitor.monitor_id,
            entity_ids=ids,
            request_id=request_id,
        )

    def check(
        self, tables: ReleasedTables, now_h: float, frame_of, log: Log
    ) -> list[dict[str, Any]]:
        """Trips: entity, monitor and z where the statistic crosses ``z`` again."""
        if now_h < self.next_h or not self.items:
            return []
        cfg, trips = self.cfg, []
        self.next_h = now_h + cfg["every_h"]
        for m in self.items:
            frame = frame_of(m.hyp, tables)
            if m.hyp.column not in frame or now_h - m.last_trip_h < cfg["window_h"]:
                continue
            start = now_h - cfg["window_h"]
            result = compare(frame, m.hyp.entity_col, m.hyp.column, start, now_h)
            for entity in m.entity_ids:
                z = m.hyp.direction * float(result["z"].get(entity, float("nan")))
                if z >= cfg["z"]:
                    m.last_trip_h = now_h
                    trip = {
                        "monitor_id": m.monitor_id,
                        "entity_id": entity,
                        "view": m.hyp.view,
                    }
                    trips.append(
                        trip
                        | {"column": m.hyp.column, "z": round(z, 2), "since_h": start}
                    )
                    log(
                        "monitor_trip",
                        monitor_id=m.monitor_id,
                        entity_id=entity,
                        rule=f"{m.hyp.column} z >= {cfg['z']}",
                        z=z,
                    )
                    break
        return trips
