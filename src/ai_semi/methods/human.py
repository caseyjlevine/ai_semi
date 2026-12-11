"""Human mode: SPC charts, the fixed script and commonality in one copy, as fabs work
today with people: the engineer reacts to all three, round robin."""

from __future__ import annotations

from typing import Any

from ai_semi.context import RunContext
from ai_semi.interfaces import Method
from ai_semi.methods.attention import Attention, Free
from ai_semi.methods.checker import Checker
from ai_semi.methods.commonality import Commonality
from ai_semi.methods.fixed_script import FixedScript
from ai_semi.methods.spc import SPC
from ai_semi.types import Decision, Request, Row

STREAMS = ("spc", "fixed_script", "commonality")  # each machine's turn order


class Human(Method):
    """The three streams feed the engineers. A machine's next lead comes from the
    stream whose turn it is there (SPC, the script, commonality), skipping a stream
    with no lead waiting. A verdict goes only to the stream whose lead it answers, so
    each stream's alarm level moves with its own verdicts; other rows go to all three.
    With ``[human] one_at_a_time`` a tool's one engineer takes one alarm or data stream
    at a time instead (:class:`Attention`).

    Args:
        cfg: ``methods.toml``.
    """

    name = "human"
    runtime = ("free",)  # the loop's cool-down rule, handed over by the loop

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.parts = {"spc": SPC(cfg), "fixed_script": FixedScript(cfg)}
        self.parts["commonality"] = Commonality(cfg)
        self.turn: dict[str, int] = {}  # machine -> the stream next in turn (index)
        self.owner: dict[int, str] = {}  # request id -> the stream whose lead it was
        on = cfg.get("human", {}).get("one_at_a_time", False)
        self.attention = Attention(cfg) if on else None
        self.free: Free | None = None

    @property
    def checker(self) -> Checker:
        """The script's checker (the loop relogs a continued run's claims)."""
        return self.parts["fixed_script"].checker

    @property
    def tables(self):
        """Released rows seen so far (from the SPC stream)."""
        return self.parts["spc"].tables

    def bind(self, ctx: RunContext) -> None:
        super().bind(ctx)
        for part in self.parts.values():
            part.bind(ctx)

    def set_free(self, free: Free) -> None:
        """The loop's rule for whether an entity may be sent a request now."""
        self.free = free

    def step(self, now_h: float, rows: list[Row]) -> Decision:
        att, script = self.attention, self.parts["fixed_script"]
        if att is not None:
            if not att.tools:  # a continued run: the tools of the rows seen before
                for source in ("lot_history", "metrology"):
                    for values in self.tables.rows.get(source, []):
                        att.learn(source, values)
            att.see(rows)
            if now_h >= script.next_sweep_h:
                script.focus = dict(att.sweep())
        out, waiting, leads = [], {}, []
        for stream, part in self.parts.items():
            mine = [r for r in rows if self.owner.get(_answers(r), stream) == stream]
            for r in part.step(now_h, mine).requests:
                r.evidence["stream"] = stream
                if r.kind != "inspect":
                    out.append(r)
                elif att is not None:
                    leads.append(r)
                else:
                    waiting.setdefault(r.entity_id, []).append(r)
        if att is not None:
            return Decision(out + att.take(now_h, leads, self.free, self.log))
        for machine, mine in waiting.items():
            turn = self.turn.get(machine, 0)
            order = STREAMS[turn:] + STREAMS[:turn]  # the stream in turn first
            out.append(min(mine, key=lambda r: order.index(r.evidence["stream"])))
        return Decision(out)

    def sent(self, request: Request, request_id: int) -> None:
        stream = request.evidence.get("stream")
        if request.kind == "inspect" and stream in STREAMS:
            self.owner[request_id] = stream
            self.turn[request.entity_id] = (STREAMS.index(stream) + 1) % len(STREAMS)
            if self.attention is not None:
                self.attention.sent(request, request_id)


def _answers(row: Row) -> int | None:
    """The request id a verdict row answers (None for any other row)."""
    v = row.values
    if row.source == "maintenance" and v.get("kind") == "engineer_verdict":
        return v.get("request_id")
    return None
