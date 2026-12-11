"""Event-log invariants of a run, checked on fresh test runs and on recorded jobs.

Unit tests checked shapes and StubLLM's happy path, so the GPU MVP
logged every failed tool call twice and nobody saw it. These checks read what a run
actually logged.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ai_semi.agents.llm import json_call

REFS = {  # event kind -> (id field, the kind that must have logged that id first)
    "review": ("claim_id", "claim"),
    "check": ("claim_id", "claim"),
    "request": ("claim_id", "claim"),
    "action": ("request_id", "request"),
    "verdict": ("request_id", "request"),
    "monitor_trip": ("monitor_id", "monitor_built"),
}
OPTIONAL_REFS = {"request": [("monitor_id", "monitor_built")]}
OPTIONAL_REFS["claim"] = [("monitor_id", "monitor_built")]


def read_events(folder: Path) -> list[dict[str, Any]]:
    """A job folder's events (``events.jsonl``)."""
    with open(folder / "events.jsonl") as handle:
        return [json.loads(line) for line in handle]


def calls_per_reply(events: list[dict[str, Any]], cache: Path) -> list[int]:
    """Tool calls in each agents-arm LLM reply, in order, read from the LLM cache."""
    out = []
    for e in events:
        if e["arm"] == "agents" and e["kind"] == "llm_call":
            msg = json.loads((cache / f"{e['data']['cache_key']}.json").read_text())
            msg = msg["message"]
            calls = msg.get("tool_calls") or json_call(
                msg.get("content", ""),
                {"compare", "run_python", "claim", "review", "request_metrology"}
                | {"set_threshold", "world_model"},
            )
            out.append(len(calls))
    return out


def problems(
    events: list[dict[str, Any]],
    earlier: list[dict[str, Any]] = (),
    replies: list[int] | None = None,
) -> list[str]:
    """Every broken invariant, one short line each.

    Args:
        events: One run's events (``kind``, ``arm``, ``t_h``, ``data``).
        earlier: A continued run's earlier events (its ids carry on).
        replies: Tool calls per agents-arm LLM reply, in order, if known.

    Returns:
        Lines like ``"agents: error logged twice at 77.2 h (review)"``.
    """
    out: list[str] = []
    arms = defaultdict(list)
    for e in events:
        arms[e["arm"]].append(e)
    for arm, evs in arms.items():
        known = defaultdict(set)
        for e in [*(x for x in earlier if x["arm"] == arm), *evs]:
            for kind, field in (("claim", "claim_id"), ("request", "request_id")):
                if e["kind"] == kind:
                    known[kind].add(e["data"][field])
            if e["kind"] == "monitor_built":
                known["monitor_built"].add(e["data"]["monitor_id"])
        out += _once(arm, evs) + _refs(arm, evs, known) + _reviews(arm, evs)
        if arm == "agents" and replies is not None:
            out += _calls(arm, evs, replies)
    return out


def _once(arm: str, evs: list[dict]) -> list[str]:
    """One failure, one event; tool_call ids run 1, 2, 3, ... without gaps."""
    out, failed = [], set()
    for e in evs:
        d = e["data"]
        if e["kind"] == "tool_call" and d["result"] == "error":
            failed.add((e["t_h"], d["tool"], d["out"][:200]))
    for e in evs:
        d = e["data"]
        if e["kind"] == "error" and (e["t_h"], d["tool"], d["error"][:200]) in failed:
            out.append(f"{arm}: error logged twice at {e['t_h']:.1f} h ({d['tool']})")
    ids = [e["data"]["call_id"] for e in evs if e["kind"] == "tool_call"]
    if ids and ids != list(range(ids[0], ids[0] + len(ids))):
        out.append(f"{arm}: tool_call ids skip or repeat")
    return out


def _refs(arm: str, evs: list[dict], known: dict[str, set]) -> list[str]:
    """Every claim_id, request_id and monitor_id referenced was logged."""
    out = []
    for e in evs:
        d, kind = e["data"], e["kind"]
        pairs = ([REFS[kind]] if kind in REFS else []) + OPTIONAL_REFS.get(kind, [])
        if kind == "leads":
            pairs = [("claim_id", "claim")]
        rows = d.get("ranked", []) if kind == "leads" else [d]
        for row in rows:
            for field, owner in pairs:
                ref = row.get(field)
                if ref is not None and ref not in known[owner]:
                    out.append(f"{arm}: {kind} names unknown {field} {ref}")
    return out


def _reviews(arm: str, evs: list[dict]) -> list[str]:
    """Each review targets a claim that was open or accepted at that time."""
    out, made, ended = [], {}, {}
    for e in evs:
        d, t = e["data"], e["t_h"]
        if e["kind"] == "claim":
            made[d["claim_id"]] = (t, d["entity_id"])
        elif e["kind"] == "review" and d["claim_id"] in made:
            if made[d["claim_id"]][0] > t or d["claim_id"] in ended:
                out.append(
                    f"{arm}: review of claim {d['claim_id']} not open at {t:.1f} h"
                )
            if d["decision"] == "reject":
                ended[d["claim_id"]] = t
        elif e["kind"] == "check" and d["decision"] == "reject":
            ended.setdefault(d["claim_id"], t)
        elif e["kind"] == "verdict":
            for claim_id, (_, entity) in made.items():
                if entity == d["entity_id"]:
                    ended.setdefault(claim_id, t)
    return out


def _calls(arm: str, evs: list[dict], replies: list[int]) -> list[str]:
    """Each LLM reply's tool calls were all made, unless a budget stopped them."""
    out, k = [], -1
    counts, stopped = defaultdict(int), set()
    for e in evs:
        if e["kind"] == "llm_call":
            k += 1
        elif e["kind"] == "tool_call" and k >= 0:
            counts[k] += 1
        elif e["kind"] == "budget" and e["data"]["refused"] == "tool calls per wake":
            stopped.add(k)
    if k + 1 != len(replies):
        return [f"{arm}: {k + 1} llm_call events, {len(replies)} replies"]
    for i, n in enumerate(replies):
        if counts[i] != n and not (i in stopped and counts[i] < n):
            out.append(f"{arm}: reply {i} asked {n} tool calls, {counts[i]} logged")
    return out
