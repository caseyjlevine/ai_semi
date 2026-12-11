"""Agent-facing tools under real and hostile input. Each call returns a result or a
ValueError naming the valid choices; anything else is a harness bug. StubLLM only
sends what the code expects, so these tests use a real model's calls (GPU MVP run A),
fuzzed arguments, and the inputs the agents are actually shown."""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from ai_semi.agents.agent import Agent
from ai_semi.agents.sandbox import VIEWS
from ai_semi.agents.team import TOOLS, AgentTeam
from ai_semi.agents.tools import ENTITY_COLUMN, LibraryTool
from ai_semi.config import load
from ai_semi.context import EventLog, RunContext
from ai_semi.fab.line import FabLine
from ai_semi.fab.process import Scheduled
from ai_semi.types import Row

DATA = Path(__file__).parent / "data"
SEED_A, NOW_H = 830416, 120.0  # GPU MVP run A's fab: the same chamber and tool ids
USABLE = re.compile(r"\[[^\]]*\]|\('[^)]*\)|must |one of")  # names the choices
CHAMBER = "T7C7D-chamber-B"
RENAMED = re.compile(r"\b(T[0-9A-F]{4})-([AB])\b")  # run A's IDs, before the rename
SCALAR = "def value(frame):\n    return frame['chamber_pressure_mtorr_mean'].mean()"


@pytest.fixture(scope="module")
def fab_rows_a(tables) -> list[Row]:
    cfg = load("fab")
    fab = FabLine(
        cfg, tables, SEED_A, "single_bad_chamber", Scheduled(cfg["maintenance"]), 21.0
    )
    return fab.advance(NOW_H)


@pytest.fixture
def fab_team(fab_rows_a, tmp_path) -> AgentTeam:
    """An agent team that has seen run A's first 120 h, with a sandbox."""
    method = AgentTeam(load("methods") | {"agents": load("agents")})
    method.bind(RunContext("agents", tmp_path, EventLog()))
    method.tables.add(fab_rows_a)
    method.now_h = NOW_H
    yield method
    method.close()


def outcome(method: AgentTeam, tool: Any, args: Any) -> str:
    """ "ok", "usable" (a ValueError naming the choices), "agent code" (run_python's
    own traceback), or "bad: ..." for anything else (a harness bug)."""
    try:
        tool.call(dict(args), method)
    except ValueError as error:
        return "usable" if USABLE.search(str(error)) else f"bad: {tool.name} {error}"
    except RuntimeError as error:  # the agent's code failed; its traceback goes back
        return "agent code" if tool.name == "run_python" else f"bad: {error!r}"
    except Exception as error:  # noqa: BLE001 (any other exception is the bug)
        return f"bad: {tool.name}({args}) {type(error).__name__}: {error}"
    return "ok"


def bad(seen: Counter) -> list[str]:
    return sorted({k if isinstance(k, str) else k[1] for k in seen if "bad" in str(k)})


def test_real_model_tool_calls_replay_to_results_or_usable_errors(fab_team):
    text = RENAMED.sub(r"\1-chamber-\2", (DATA / "mvp_a_tool_calls.json").read_text())
    calls = json.loads(text)["calls"]
    seen = Counter()
    for call in calls:
        args = call["arguments"]
        args = json.loads(args) if isinstance(args, str) else args
        seen[outcome(fab_team, TOOLS[call["name"]](), args)] += 1
    assert bad(seen) == []
    assert sum(seen.values()) == len(calls) == 271 and seen["ok"] > 0, seen


def _numeric(frame) -> str:
    cols = [c for c in frame.select_dtypes("number") if not c.endswith("_h")]
    return cols[-1] if cols else "nope"


def fuzz_calls(method: AgentTeam) -> list[tuple[str, dict[str, Any]]]:
    """Every view x entity type, then each argument missing or of a wrong type."""
    out = []
    for view in [*VIEWS, "", "nope", None]:
        frame = method.tables.view(view) if view in VIEWS else None
        for column in ([_numeric(frame)] if frame is not None else []) + ["lot_id"]:
            for kind in [*ENTITY_COLUMN, "", "sensor", None]:
                args = {"view": view, "column": column, "entity_type": kind}
                out.append(("compare", args | {"window_h": 24.0}))
                for entity in (CHAMBER, "nope"):
                    claim = {"entity_id": entity, "direction": 1, "since_h": 96.0}
                    out.append(("claim", args | claim))
    valid = {
        "compare": {"view": "sensor", "column": "rf_power_w_mean"}
        | {"entity_type": "etch_chamber", "window_h": 24.0},
        "claim": {"view": "depth", "column": "depth_resid"}
        | {"entity_type": "etch_chamber", "entity_id": CHAMBER}
        | {"direction": -1, "since_h": 96.0, "code": "", "script": ""},
        "review": {"claim_id": 1, "decision": "keep", "reason": "r"},
        "request_metrology": {"entity_id": CHAMBER, "k": 3},
        "world_model": {"entity_id": CHAMBER, "entity_type": "etch_chamber"},
        "set_threshold": {"which": "checker", "alpha": 0.05, "reason": "r"},
        "run_python": {"code": "print(len(tables['sensor']))"},
    }
    bad = [None, "", "nope", 7, -1.5, [], {}, "nan", True]
    for name, args in valid.items():
        out.append((name, args))
        for key in args:
            out.append((name, {k: v for k, v in args.items() if k != key}))
            out += [(name, args | {key: value}) for value in bad]
    return out


CRASHES = (  # GPU MVP run A, claims 4 and 12: committed, never testable
    "def value(frame):\n    return compare(column='x', entity_type='etch_chamber')",
    "def value(frame):\n    return frame['nope']",
    "1/0",
)


def test_fuzzed_tool_arguments_give_results_or_usable_errors(fab_team):
    seen = Counter()
    for name, args in fuzz_calls(fab_team):
        seen[(name, outcome(fab_team, TOOLS[name](), args))] += 1
    entry = {"name": "lib", "description": "d", "key": "k", "code": ""}
    entry |= {"view": "sensor", "column": "rf_power_w_mean"}
    entry |= {"entity_type": "etch_chamber"}
    for window in (24.0, None, "nope", [], -5.0):
        seen[
            ("library", outcome(fab_team, LibraryTool(entry), {"window_h": window}))
        ] += 1
    assert bad(seen) == []
    assert seen[("claim", "ok")] and seen[("compare", "ok")], seen
    claim = {"view": "depth", "column": "depth_resid", "entity_type": "etch_chamber"}
    claim |= {"entity_id": CHAMBER, "direction": -1, "since_h": 96.0}
    for code in CRASHES:  # refused, with the error, instead of committed
        assert outcome(fab_team, TOOLS["claim"](), claim | {"code": code}) == "usable"


def test_claim_script_returning_one_number_is_a_clear_error(fab_team):
    args = {"view": "sensor", "column": "chamber_pressure_mtorr_mean"}
    args |= {"entity_type": "etch_chamber", "entity_id": CHAMBER}
    args |= {"direction": 1, "since_h": 96.0, "code": SCALAR}
    with pytest.raises(ValueError, match="one number per row"):
        TOOLS["claim"]().call(args, fab_team)
    assert not fab_team.checker.claims  # GPU MVP: 5 claims became constant columns


def test_claim_script_that_fails_its_trial_run_is_refused(fab_team):
    args = {"view": "sensor", "column": "chamber_pressure_mtorr_mean"}
    args |= {"entity_type": "etch_chamber", "entity_id": CHAMBER}
    args |= {"direction": 1, "since_h": 96.0, "code": CRASHES[0]}
    with pytest.raises(ValueError, match="TypeError"):
        TOOLS["claim"]().call(args, fab_team)
    assert not fab_team.checker.claims


def test_claim_refuses_a_script_name_not_in_the_library(fab_team):
    args = {"view": "sensor", "column": "chamber_pressure_mtorr_mean"}
    args |= {"entity_type": "etch_chamber", "entity_id": CHAMBER}
    args |= {"direction": 1, "since_h": 96.0}
    for extra in ({"script": "value"}, {"script": "library tool", "code": SCALAR}):
        with pytest.raises(ValueError, match="library"):  # A: every claim sent one
            TOOLS["claim"]().call(args | extra, fab_team)
    assert not fab_team.checker.claims


def synthetic_team() -> tuple[AgentTeam, list[list[Row]]]:
    """test_agents' synthetic fab: C3 shifts twice, an engineer verdict in between."""
    from test_agents import fab_rows, team, verdict

    hours = fab_rows([(200, 300), (420, 520)], 520)
    hours[305] = hours[305] + [verdict("C3", 305.0)]
    return team(), hours


def test_every_id_an_agent_is_shown_is_accepted_by_its_tool(monkeypatch):
    method, hours = synthetic_team()
    checked, refused, original = Counter(), [], Agent.run

    def probe(team: AgentTeam, name: str, tool: Any, args: dict[str, Any]) -> None:
        try:  # the wake's own guard would swallow a raise here
            tool.call(args, team)
            checked[name] += 1
        except Exception as error:  # noqa: BLE001 (recorded, asserted below)
            refused.append(f"{name}({args}) at {team.now_h} h: {error}")

    def check_then_run(self, real, live, extra):
        names = {t.name for t in [*self.tools, *extra]}
        team = copy.deepcopy(real)  # the tools act on a copy
        if "review" in names:
            for c in live.get("claims", []) + live.get("pending", []):
                args = {"claim_id": c["claim_id"], "decision": "keep"}
                probe(team, "review", TOOLS["review"](), args)
        for t in live.get("trips", []):
            if "compare" in names:
                args = {"view": t["view"], "column": t["column"]}
                args |= {"entity_type": "etch_chamber"}
                probe(team, "compare", TOOLS["compare"](), args)
            if "request_metrology" in names:
                args = {"entity_id": t["entity_id"]}
                probe(team, "request_metrology", TOOLS["request_metrology"](), args)
        if "claim" in names:
            for f in live.get("findings", []):
                keys = ("view", "column", "entity_type", "entity_id", "since_h")
                args = {k: f[k] for k in keys} | {"script": f["script"]}
                args |= {"direction": 1 if f["z"] > 0 else -1}
                probe(team, "claim", TOOLS["claim"](), args)
        for tool in extra:
            probe(team, "library", tool, {})
        return original(self, real, live, extra)

    monkeypatch.setattr(Agent, "run", check_then_run)
    for hour, rows in enumerate(hours, start=1):
        method.step(float(hour), rows)
    assert refused == []
    assert all(checked[k] for k in ("review", "compare", "claim", "library")), checked
