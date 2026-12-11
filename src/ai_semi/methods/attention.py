"""The human arm's attention: one engineer per tool, on one alarm or data
stream at a time.

An engineer building a model to detect gas-flow anomalies is not also building one for
pressure. Charts still alarm on every stream; the engineer acts on an alarm at once if
free.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from ai_semi.engineer import tool_of
from ai_semi.types import Request, Row

ROUTE = {"dep": "dep_tool", "litho": "scanner", "etch": "etch_chamber"}  # lot step
Free = Callable[[str, float], bool]  # the loop's own rule: may this entity be sent now


def stream_of(view: str, column: str, names: Iterable[str]) -> str:
    """A screened column's data stream: the stream name it starts with (a sensor's lot
    means and trace summaries are one stream), else its view (depth, defect, film)."""
    return next((s for s in names if column.startswith(f"{s}_")), view)


def _ident(request: Request) -> tuple | None:
    """What a dropped lead was (a claim, a low-yield lot), so it is not taken again;
    None for a chart lead, which new alarms renew."""
    ev = request.evidence
    if ev.get("claim_id") is not None:
        return ("claim", ev["claim_id"])
    if ev.get("last_low_h") is not None:
        return (request.entity_id, "low", ev["last_low_h"])
    return None


class Attention:
    """Per tool: busy from a lead's request until its verdict; the tool's other leads
    wait in arrival order, and one that waits longer than the charts' lead window is
    dropped. A lead whose entity the loop still cools down waits there, not here. At
    each script sweep a free engineer works the tool's next data stream, in the
    configured turn order; a busy one works none. Commonality's leads join only on a
    yield turn.

    Args:
        cfg: ``methods.toml`` (``[human]`` and ``[spc] lead_window_h``).
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.streams: dict[str, list[str]] = cfg["human"]["streams"]
        self.wait_h = cfg["spc"]["lead_window_h"]
        self.tools: dict[str, str] = {}  # tool -> entity type (its streams' list)
        self.turn: dict[str, int] = {}  # tool -> streams worked so far
        self.focus: dict[str, str] = {}  # tool -> the stream worked since the sweep
        self.busy: dict[int, tuple[str, tuple[str, str]]] = {}  # request -> tool, lead
        self.waiting: list[dict[str, Any]] = []  # in arrival order
        self.dropped: set[tuple] = set()

    def see(self, rows: list[Row]) -> None:
        """Learn the tools rows name; free a tool when its request's verdict comes."""
        for row in rows:
            v = row.values
            if row.source == "maintenance" and v.get("kind") == "engineer_verdict":
                self.busy.pop(v.get("request_id"), None)
            else:
                self.learn(row.source, v)

    def learn(self, source: str, v: dict[str, Any]) -> None:
        """Note the tools one released row names (a continued run: each row seen)."""
        if source == "lot_history" and v.get("step") in ROUTE:
            kind = ROUTE[v["step"]]
            self.tools.setdefault(tool_of(kind, v["chamber_id"]), kind)
        elif source == "lot_history" and v.get("step") == "start":
            self.tools.setdefault(v["supplier"], "supplier")
            self.tools.setdefault(v["product"], "product")
        elif source == "metrology" and v.get("metrology_tool_id"):
            self.tools.setdefault(v["metrology_tool_id"], "metrology_tool")

    def sweep(self) -> dict[str, str]:
        """A script sweep: each free tool's next stream (the new focus)."""
        busy = {tool for tool, _ in self.busy.values()}
        self.focus = {}
        for tool, kind in self.tools.items():
            names = self.streams.get(kind) or []
            if tool in busy or not names:
                continue
            done = self.turn.get(tool, 0)
            self.focus[tool], self.turn[tool] = names[done % len(names)], done + 1
        return self.focus

    def take(
        self, now_h: float, leads: list[Request], free: Free | None, log
    ) -> list[Request]:
        """Queue new leads, drop stale ones; return one lead per free tool."""

        def held(
            r: Request,
        ) -> bool:  # the loop's cool-down, not the engineer, holds it
            return free is not None and not free(r.entity_id, now_h)

        present = {(r.entity_id, r.evidence["stream"]): r for r in leads}
        inflight = {lead for _, lead in self.busy.values()}
        kept = []
        for item in self.waiting:
            r = present.pop(item["key"], None)
            if r is None or held(r):
                continue  # its stream no longer has it (an alarm aged out), or cooling
            waited_h = now_h - item["since_h"]
            if waited_h > self.wait_h:
                stream = item["key"][1]
                log(
                    "lead_dropped",
                    entity_id=r.entity_id,
                    stream=stream,
                    waited_h=waited_h,
                )
                if _ident(r) is not None:
                    self.dropped.add(_ident(r))
                continue
            kept.append(item | {"request": r})
        for key, r in present.items():
            tool = tool_of(r.entity_type, r.entity_id)
            off_turn = key[1] == "commonality" and self.focus.get(tool) != "yield"
            if key in inflight or off_turn or _ident(r) in self.dropped or held(r):
                continue
            kept.append({"key": key, "tool": tool, "since_h": now_h, "request": r})
        self.waiting = kept
        busy, out = {tool for tool, _ in self.busy.values()}, []
        for item in kept:
            if item["tool"] not in busy:
                out.append(item["request"])
                busy.add(item["tool"])
        return out

    def sent(self, request: Request, request_id: int) -> None:
        """The loop sent a lead: its tool is busy until the verdict."""
        key = (request.entity_id, request.evidence.get("stream"))
        tool = tool_of(request.entity_type, request.entity_id)
        self.busy[request_id] = (tool, key)
        self.waiting = [w for w in self.waiting if w["key"] != key]
