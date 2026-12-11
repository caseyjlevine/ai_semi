"""Event-log invariants (tests/event_checks.py) on a fresh run and on recorded jobs."""

from __future__ import annotations

from pathlib import Path

import pytest
from event_checks import calls_per_reply, problems, read_events

from ai_semi.config import RESULTS_DIR, find


def recorded(relative: str) -> Path:
    """A recorded run in the results folders (``local.toml``); none in a fresh clone."""
    try:
        return find(relative)
    except FileNotFoundError:
        return RESULTS_DIR / relative  # missing: its test skips


RUNS = recorded("runs/86382e3fc141").parent
SMOKE = recorded("mvp_smoke/20261118-044002_smoke")
FIXED_NOV_18 = "error logged twice"  # recorded before the fix


def test_fresh_team_run_keeps_event_invariants():
    from test_agents import fab_rows, team, verdict

    method, replies = team(), []
    chat = method.llm.chat

    def chat_with_a_bad_call(messages, tools):
        reply = chat(messages, tools)
        if messages[-1]["role"] == "user":  # each turn's first reply: one bad call
            reply.tool_calls = [*reply.tool_calls, {"name": "nope", "arguments": {}}]
        replies.append(len(reply.tool_calls))
        return reply

    method.llm.chat = chat_with_a_bad_call
    for hour, rows in enumerate(fab_rows([(200, 300)], 330), start=1):
        rows = rows + ([verdict("C3", 305.0)] if hour == 306 else [])
        method.step(float(hour), rows)
    events = [e | {"arm": "agents"} for e in method.ctx.events.events]
    failed = [
        e for e in events if e["kind"] == "tool_call" and e["data"]["result"] == "error"
    ]
    assert failed and problems(events, replies=replies) == []


@pytest.mark.parametrize(
    "folder, earlier",
    [
        (RUNS / "86382e3fc141", None),  # GPU MVP run A
        (RUNS / "49ad49850d1a", RUNS / "86382e3fc141"),  # run B continues A
        (SMOKE / "jobA_all_arms", None),
        (SMOKE / "jobB_continued_wm2", SMOKE / "jobA_all_arms"),
    ],
    ids=["mvp_a", "mvp_b", "smoke_a", "smoke_b"],
)
def test_recorded_runs_keep_event_invariants(folder: Path, earlier: Path | None):
    if not folder.exists():
        pytest.skip(f"no recorded run at {folder}")
    events = read_events(folder)
    cache = RUNS.parent / "llm_cache"  # the MVP runs' cache, beside them
    llm = any(e["kind"] == "llm_call" and e["data"]["model"] != "stub" for e in events)
    found = problems(
        events,
        read_events(earlier) if earlier else [],
        calls_per_reply(events, cache) if llm else None,
    )
    assert [p for p in found if FIXED_NOV_18 not in p] == []


def test_event_size_limit_counts_characters_not_json_escapes():
    from ai_semi.context import MAX_EVENT_CHARS, EventLog

    log = EventLog()
    text = "\u00e9" * (MAX_EVENT_CHARS // 2)  # 6 characters each once escaped
    log.write({"t_h": 0.0, "arm": "a", "source": "s", "kind": "k", "data": {"x": text}})
    assert log.events[-1]["data"]["x"] == text
