"""The full MVP, end to end (smoke, rare): every method, the agent team on StubLLM
with all its pieces, a data mask and the explorer file, then its continuation, ranked
by throughput; and a two-arm WM2 job, then its continuation, the one world model,
fitted small: this checks wiring, not training."""

from __future__ import annotations

import json
from collections import Counter

import pytest
from event_checks import problems, read_events
from test_explorer import assert_contract
from test_wm2_ranker import SMALL

from ai_semi.context import EventLog
from ai_semi.job import Job

ARMS = ["status_quo", "spc", "commonality", "fixed_script", "agents"]
MVP_ROLES = {
    "search": ["compare", "run_python", "request_metrology"],
    "test": ["compare", "run_python", "claim", "set_threshold"],
    "critic": ["review"],
}


def kinds(folder, arm: str) -> Counter:
    events = EventLog.read(folder / "events.jsonl")
    return Counter(e["kind"] for e in events if e["arm"] == arm)


@pytest.mark.smoke
def test_mvp_runs_end_to_end_and_continues(tmp_path, tables):
    job = {"days": 8, "arms": ARMS, "ranker": "throughput", "explorer": True}
    run = {"job": job | {"hide": ["defect.edge_count"]}}
    agents = {"roles": MVP_ROLES}
    first = Job({"run": run, "agents": agents}, tmp_path, tables)
    result = first.run()
    assert set(result["score"]) == set(ARMS)
    doc = assert_contract((first.folder / "explorer_run.json").read_text())
    assert doc["meta"]["model"] == "stub" and doc["truth"]["faults"]
    agents_k = kinds(first.folder, "agents")
    for kind in ("wake", "tool_call", "claim", "review", "check", "llm_call"):
        assert agents_k[kind] > 0, kind
    assert all(kinds(first.folder, arm)["start"] == 1 for arm in ARMS)
    assert kinds(first.folder, "fixed_script")["check"] > 0
    print({arm: dict(kinds(first.folder, arm)) for arm in ARMS})
    assert problems(read_events(first.folder)) == []

    arms = ["status_quo", "spc", "agents"]
    later = run | {"job": job | {"days": 1, "arms": arms, "seed": 5002}}
    later["job"]["continue_from"] = first.job_id
    second = Job({"run": later, "agents": agents}, tmp_path, tables)
    second.run()
    doc = assert_contract((second.folder / "explorer_run.json").read_text())
    assert doc["meta"]["count_from_h"] == 192.0
    assert doc["meta"]["continued_from"] == first.job_id
    print(json.dumps({arm: dict(kinds(second.folder, arm)) for arm in arms}))
    assert problems(read_events(second.folder), read_events(first.folder)) == []

    two = {"days": 8, "arms": ["status_quo", "spc"], "ranker": "wm2", "explorer": True}
    third = Job({"run": {"job": two, "ranker": {"wm2": SMALL}}}, tmp_path, tables)
    third.run()
    two |= {"days": 1, "continue_from": third.job_id, "seed": 5002}
    fourth = Job({"run": {"job": two, "ranker": {"wm2": SMALL}}}, tmp_path, tables)
    fourth.run()
    doc = assert_contract((fourth.folder / "explorer_run.json").read_text())
    fits = [e["data"] for e in doc["events"] if e["kind"] == "wm_fit"]
    assert fits and fits[0]["n_sorted_lots"] > 0, fits  # WM2 carried its history
