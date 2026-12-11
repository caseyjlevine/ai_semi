"""Agents in later blocks find and reuse earlier blocks' models, code and outcomes:
trained models, code, and the strategies that worked or failed."""

from __future__ import annotations

import base64
import json
import pickle
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_agents import fab_rows, verdict
from test_gpu import MODEL
from test_kept import BLOCK3, SEED, records, run_python, script

from ai_semi.agents import past
from ai_semi.agents.learning import learn
from ai_semi.agents.team import AgentTeam, _tools, _wake_input
from ai_semi.config import load
from ai_semi.context import EventLog, RunContext
from ai_semi.job import restore
from ai_semi.methods import checker as checker_module
from ai_semi.methods.checker import Checker, Claim, Hypothesis
from ai_semi.released import ReleasedTables

FEATURES = ("model_claims", "past_work")
CLAIM = {"view": "sensor", "column": "fitted", "entity_type": "etch_chamber"}
CLAIM |= {"entity_id": "C3", "direction": 1, "since_h": 6.0, "code": MODEL}
MARKER = "PLANTED-7Q"  # in truth, the score, other arms and a replay: never imported
A, B, C, R = "a" * 12, "b" * 12, "c" * 12, "r" * 12

CAP = load("agents")["team"]["max_result_chars"]  # a tool result's cut


def block(root: Path, job: str, earlier: str, until: int, saved=None) -> AgentTeam:
    """One block of a chain at ``until`` h, in ``runs/<job>/agents`` like a job's."""
    cfg = load("methods")
    agents = {"team": {"features": FEATURES}, "budgets": {"tool_calls_per_wake": 12}}
    method = AgentTeam(cfg | {"agents": load("agents", agents)})
    method.acfg["sandbox"] = method.acfg["sandbox"] | {"preload": []}
    if saved is not None:
        restore(method, saved, cfg["checker"])
    for rows in fab_rows([(6, until)], until)[int(method.now_h) :]:
        method.tables.add(rows)
    arm = provenance(root, job, earlier)
    if earlier:
        method.acfg["team"]["past_from"] = str(
            arm.parents[1] / earlier / "agents" / "past"
        )
    method.now_h = float(until)
    method.bind(RunContext("agents", arm, EventLog(), SEED))
    method.ctx.now_h = method.now_h
    return method


def provenance(root: Path, job: str, earlier: str) -> Path:
    """A run folder with the provenance a chain walk reads; its arm folder."""
    arm = root / "runs" / job / "agents"
    arm.mkdir(parents=True)
    config = {"config": {"run": {"job": {"continue_from": earlier}}}}
    (arm.parent / "provenance.json").write_text(json.dumps(config))
    return arm


def outs(method: AgentTeam, tool: str) -> list[str]:
    calls = [e["data"] for e in method.ctx.events.events if e["kind"] == "tool_call"]
    return [c["out"] for c in calls if c["tool"] == tool]


def claim(**extra) -> dict:
    args = {k: v for k, v in CLAIM.items() if k != "code"} | {"since_h": 50.0}
    return {"name": "claim", "arguments": args | extra}


def test_a_reused_models_null_holds_only_windows_from_its_training_datas_end(
    monkeypatch,
):
    cfg = load("methods")["checker"]
    tables = ReleasedTables()
    for rows in fab_rows([], 400):
        tables.add(rows)
    starts, real = [], checker_module.compare

    def spy(frame, entity_col, column, start, *rest):
        starts.append(start)
        return real(frame, entity_col, column, start, *rest)

    monkeypatch.setattr(checker_module, "compare", spy)
    base = {"view": "sensor", "column": "x_mean", "entity_type": "etch_chamber"}
    base |= {"entity_col": "chamber_id", "direction": 1, "since_h": 380.0}
    checker = Checker(cfg)

    def null(entity: str, **hyp) -> int:
        starts.clear()
        claim = checker.register(Hypothesis(**base, entity_id=entity, **hyp), tables,
                                 390.0, lambda *a, **k: None)  # fmt: skip
        return len(claim.null)

    assert null("C0", state="s", fitted_h=200.0) > 0
    assert len(starts) == 7 and min(starts) >= 200.0  # 356, 332, ... 212 h
    assert null("C1", state="s") == 0 and starts == []  # a refit starts empty
    assert null("C2", state="s", fitted_h=390.0) == 0 and starts == []
    assert null("C3") > 0 and len(starts) == cfg["lookback_h"] // cfg["window_h"]


def test_block_b_finds_block_as_model_code_and_outcomes_and_reuses_it_both_ways(
    tmp_path,
):
    a = block(tmp_path, A, "", 24)
    script(a, {"test": [run_python("print('rows', len(tables['sensor']))"),
                        {"name": "claim", "arguments": CLAIM}]})  # fmt: skip
    try:
        a._wake("sweep", [])
    finally:
        a.close()
    (first,) = a.checker.claims.values()
    fit = next(r for r in records(a) if r["kind"] == "fit")
    a.log("check", claim_id=1, decision="accept", e_value=25.0)  # as the checker logs
    first.status = "accepted"
    learn(a, verdict("C3", 24.0, "no_fault_found"))
    fitted = pickle.loads(base64.b64decode(first.hyp.state)).intercept_

    b = block(tmp_path, B, A, 60, saved=a.state())
    searches = [{"kind": "model"}, {"id": "claim 1"}, {"kind": "code", "block": 1}]
    script(b, {
        "search": [{"name": "past", "arguments": s} for s in searches],
        "test": [
            claim(model=1),
            claim(model="claim 1", refit=True, entity_id="C1"),
            claim(model=1, code=MODEL, entity_id="C2"),  # the system decides "as is"
            {"name": "run_python",
             "arguments": {"code": "print(state.intercept_)", "model": 1}},
            {"name": "run_python",
             "arguments": {"code": "print(state.intercept_)", "model": 1,
                           "refit": True}},
        ],
    })  # fmt: skip
    try:
        b._wake("sweep", [])
    finally:
        b.close()

    listed, shown, code = outs(b, "past")
    assert "claim 1" in listed and "model" in listed and "accepted" in listed
    assert "def fit" in shown and "no_fault_found" in shown
    assert "rows" in code and "code 1.1" in code
    loaded, refit = b.checker.claims[2], b.checker.claims[3]
    assert loaded.hyp.state == first.hyp.state and loaded.hyp.script == MODEL
    assert loaded.hyp.fitted_h == fit["t_h"] == 24.0 and len(loaded.null) > 0
    assert refit.hyp.state != first.hyp.state and refit.hyp.fitted_h is None
    assert len(refit.null) == 0 and 4 not in b.checker.claims
    errors = [o for o in outs(b, "claim") if o.startswith("error")]
    assert errors and "model or code" in errors[0]
    prints = [o.strip() for o in outs(b, "run_python")]
    assert prints[0] == str(fitted) and prints[1] != prints[0]

    store = b.past.records
    assert store[: len(a.past.records)] == a.past.records  # block A's lines, whole
    entries = b.past.entries()
    assert entries["claim 1"]["outcome"] == "accepted"
    assert entries["claim 1"]["verdict"] == "no_fault_found"
    assert entries["claim 1"]["model"]["fit_call"] == fit["call"]
    assert entries["claim 2"]["model"]["reused"] == {"model": "claim 1", "as": "loaded"}
    assert entries["claim 2"]["model"]["fit_h"] == 24.0
    assert entries["claim 3"]["model"]["reused"] == {"model": "claim 1", "as": "refit"}
    assert entries["claim 3"]["model"]["fit_h"] == 60.0
    ran = [e for e in entries.values() if e["kind"] == "code" and e["block"] == 2]
    assert [e["model"]["as"] for e in ran] == ["loaded", "refit"]
    kept = [r for r in records(b) if r["kind"] == "run_python"]
    assert [r["reuse"]["as"] for r in kept] == ["loaded", "refit"]
    live, _ = _wake_input(b, "sweep", [])  # pulled, not pushed: the input is unchanged
    assert set(live) == {"now_h", "why", "trips", "claims", "verdicts", "cases"}


def event(t_h: float, arm: str, kind: str, **data) -> str:
    return json.dumps(
        {"t_h": t_h, "arm": arm, "source": "x", "kind": kind, "data": data}
    )


def turns(*calls: tuple[str, str]) -> list[str]:
    """Transcript lines: each run_python call, then its result."""
    lines = []
    for code, result in calls:
        call = {"function": {"name": "run_python", "arguments": {"code": code}}}
        lines.append({"role": "assistant", "content": "", "tool_calls": [call]})
        lines.append({"role": "tool", "content": result, "tool_name": "run_python"})
    return [
        json.dumps({"t_h": 1.0, "role": "search", "n": 1, "message": m}) for m in lines
    ]


def fake_run(root: Path, job: str, earlier: str, events: list, transcript: list):
    arm = provenance(root, job, earlier)
    (arm / "sealed").mkdir()
    (arm / "sealed" / "truth.json").write_text(json.dumps({"fault": MARKER}))
    (arm.parent / "score.json").write_text(json.dumps({"fault": MARKER}))
    (arm.parent / "events.jsonl").write_text("\n".join(events) + "\n")
    (arm / "transcript.jsonl").write_text("\n".join(transcript) + "\n")


def test_the_import_takes_the_chains_agents_arm_only_and_nothing_from_truth(tmp_path):
    fake_run(
        tmp_path,
        A,
        "",
        [
            event(10.0, "agents", "claim", claim_id=1),
            event(10.0, "human", "claim", claim_id=7, entity_id=MARKER),
            event(34.0, "agents", "check", claim_id=1, decision="accept", e_value=25.0),
            event(40.0, "agents", "verdict", entity_id="C3", verdict="repaired"),
            event(41.0, "human", "verdict", entity_id=MARKER, verdict="repaired"),
        ],
        turns(("print(1)", "1"), ("1/0", "error: ZeroDivisionError: division by zero")),
    )
    fake_run(
        tmp_path,
        B,
        A,
        [
            event(510.0, "agents", "claim", claim_id=1, carried=True),
            event(510.0, "agents", "claim", claim_id=2),
            event(600.0, "agents", "check", claim_id=2, decision="reject", e_value=0.4),
        ],
        turns(("print('b')", "b")),
    )
    fake_run(
        tmp_path,
        R,
        A,
        [event(20.0, "agents", "claim", claim_id=1)],
        turns((f"print('{MARKER}')", MARKER)),
    )  # a replay of block A
    checker = Checker(load("methods")["checker"])
    for n, entity, at in ((1, "C3", 10.0), (2, "C1", 510.0)):
        hyp = Hypothesis("sensor", "x_mean", "etch_chamber", "chamber_id", entity, 1,
                         at - 5, by="test", script="")  # fmt: skip
        checker.claims[n] = Claim(n, hyp, at, at, np.array([]))
    folder = provenance(tmp_path, C, B) / "past"
    folder.mkdir()  # as the run's store() makes it
    earlier = tmp_path / "runs" / B / "agents" / "past"  # absent: block B is older
    store = past.PastWork(folder, str(earlier), checker, 700.0)

    blocks = [(r["block"], r["job"]) for r in store.records if r["kind"] == "block"]
    assert blocks == [(1, A), (2, B), (3, C)]
    entries = store.entries()
    assert (
        entries["claim 1"]["outcome"] == "accepted" and entries["claim 1"]["block"] == 1
    )
    assert entries["claim 1"]["verdict"] == "repaired"
    assert (
        entries["claim 2"]["outcome"] == "expired" and entries["claim 2"]["block"] == 2
    )
    assert entries["inspection 1.1"]["claims"] == ["claim 1"]
    assert [entries[f"code {n}"]["outcome"] for n in ("1.1", "1.2", "2.1")] == [
        "ok", "error", "ok"]  # fmt: skip
    assert "division by zero" in entries["code 1.2"]["out"]
    assert len(entries) == 6 and MARKER not in (folder / "past.jsonl").read_text()
    source = Path(past.__file__).read_text()
    assert not any(word in source for word in ("sealed", "score", "truth"))

    accepted = store.look({"kind": "claim", "outcome": "accepted"}, checker, CAP)
    assert "claim 1" in accepted and "claim 2" not in accepted
    later = store.look({"block": 2}, checker, CAP)
    assert "claim 2" in later and "code 2.1" in later and "code 1.1" not in later
    assert "1/0" in store.look({"id": "code 1.2"}, checker, CAP)
    for bad in ({"kind": "plans"}, {"id": "claim 99"}):
        with pytest.raises(ValueError):
            store.look(bad, checker, CAP)
    assert _tools(["past"], set()) == []
    assert [t.name for t in _tools(["past"], {"past_work"})] == ["past"]


# Old run_python errors, as block 3's transcript has them: the traceback, then stdout
FRAMES = """Traceback (most recent call last):
  File "/agentlib/server.py", line 66, in child
    exec(compile(request["code"], "<agent>", "exec"), scope)
  File "<agent>", line 13, in <module>
    k = self._get_label_or_level_values(by[0], axis=axis)
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
"""
CODE_3_113 = f"error: RuntimeError: {FRAMES}KeyError: 'end_h'\nMAINT >= 1485: [{{}}]\n"
CHAINED = (
    f"error: RuntimeError: {FRAMES}KeyError: 'measured_h'\n\nThe above exception was "
    f"the direct cause of the following exception:\n\n{FRAMES}"
    "KeyError: 'Column not found: known_at_h'\nTables: ['defect', 'sensor']\n"
)


def test_an_imported_error_shows_its_exception_never_a_line_of_its_output(tmp_path):
    """Failed strategies are kept with why they failed; an old result ran the
    traceback and the stdout together, so the exception line is the one after the last
    traceback's frames, or the record says it can't be read."""
    path = tmp_path / "transcript.jsonl"
    no_traceback = "error: RuntimeError: the jail said\nsomething printed"
    killed = "error: RuntimeError: no result: killed or over 60.0 s"
    results = (CODE_3_113, CHAINED, killed, no_traceback, "ok\n")
    path.write_text("\n".join(turns(*((f"c{i}", r) for i, r in enumerate(results)))))
    got = [(r["ok"], r["out"]) for r in past._codes(path, 3)]
    assert got == [
        (False, "KeyError: 'end_h'"),
        (False, "KeyError: 'Column not found: known_at_h'"),
        (False, "no result: killed or over 60.0 s"),
        (False, "the error could not be read from the record"),
        (True, "ok\n"),
    ]


def test_one_entry_shows_its_code_first_and_says_how_much_of_it_was_cut():
    """A tool result is cut at max_result_chars, so the code comes before the record
    (the record first left about 300-870 characters of code)."""
    code = "x = 1\n" * 400  # 2,400 characters
    entry = {"id": "code 4.1", "kind": "code", "block": 4, "code": code, "out": "1"}
    shown = past._show(entry, SimpleNamespace(claims={}), CAP)[:CAP]  # as agent.py cuts
    assert shown.startswith("code:\nx = 1\n") and "code left out)" in shown
    kept = shown.removeprefix("code:\n").split("\n(")[0]
    left = int(re.search(r"\((\d+) characters of code left out\)", shown)[1])
    assert code.startswith(kept) and len(kept) + left == len(code)
    short = past._show(entry | {"code": "print(1)"}, SimpleNamespace(claims={}), CAP)
    assert short.startswith("code:\nprint(1)\n") and '"id": "code 4.1"' in short
    assert "left out" not in short


@pytest.mark.skipif(not BLOCK3.exists(), reason="block 3's run is on the VM disk only")
def test_block_3s_state_restores_and_the_store_opens_with_blocks_1_to_3(tmp_path):
    cfg = load("methods")
    team_cfg = {
        "features": [
            "monitors", "tool_library", "case_memory", "think_time", "llm_cache",
            "watch_2sigma", "carried_context", "model_claims", "gpu_fit", "past_work",
        ],
        "window": 65536,
        "past_from": str(BLOCK3.parent / "past"),  # absent: block 3 ran before 049
    }  # fmt: skip
    agents = {"team": team_cfg, "llm": {"options": {"num_ctx": 65536}}}
    method = AgentTeam(cfg | {"agents": load("agents", agents)})
    restore(method, pickle.loads(BLOCK3.read_bytes())["method"], cfg["checker"])
    (tmp_path / "a1b2c3d4e5f6" / "agents").mkdir(parents=True)
    method.bind(RunContext("agents", tmp_path / "a1b2c3d4e5f6" / "agents", EventLog()))
    lines = method.past.records
    blocks = [(r["block"], r["job"]) for r in lines if r["kind"] == "block"]
    chain = ["a95d42ff8480", "eb224eeb7ff7", "bb190d49020a", "a1b2c3d4e5f6"]
    assert blocks == list(enumerate(chain, start=1))
    claims = [r for r in lines if r["kind"] == "claim"]
    assert sorted(r["claim_id"] for r in claims) == sorted(method.checker.claims)
    codes = [r for r in lines if r["kind"] == "code"]
    assert {r["block"] for r in codes} == {1, 2, 3} and all(
        r["call"] is None for r in codes
    )
    assert len([r for r in lines if r["kind"] == "inspection"]) == len(method.verdicts)


def test_a_code_run_that_reused_a_model_is_never_taken_for_a_model():
    """Job 1724bcecbc55 died at a monitor's claim (Nov 28, KeyError 'state'): a
    run_python entry keeps its reuse note under the key a claim keeps its model in."""
    checker = Checker(load("methods")["checker"])
    state = base64.b64encode(pickle.dumps("fitted")).decode()
    for n, at in ((1, 10.0), (2, 30.0)):  # claim 2: a monitor's copy of claim 1's
        hyp = Hypothesis("sensor", "x_mean", "etch_chamber", "chamber_id", "C3", 1,
                         at - 5, by="test", script="", state=state)  # fmt: skip
        checker.claims[n] = Claim(n, hyp, at, at, np.array([]))
    store = past.PastWork(None, None, checker, 0.0)
    fit = {"fit_h": 8.0, "fit_call": "000001", "tables": None}
    store.append(past.claim_line(checker.claims[1], 1, fit))
    reused = {"model": "claim 1", "as": "loaded"}
    calling = {"args": {"code": "print(state)"}, "reuse": reused}
    team = SimpleNamespace(calling=calling, kept=None, now_h=20.0, role="search")
    team.checker, team.past = checker, store
    store.code(team, {"stdout": "ok"})
    team.calling = {"tool": "script"}  # no fit in the monitor's own tool call
    store.note(team, "claim", {"claim_id": 2})

    entries = store.entries()
    assert entries["code 1.1"]["model"] == reused
    assert entries["claim 2"]["model"]["fit_h"] == 8.0  # claim 1's fit
    listed = store.look({"kind": "model"}, checker, CAP)
    assert "claim 1" in listed and "claim 2" in listed and "code 1.1" not in listed
    with pytest.raises(ValueError, match=r"models: \['claim 1', 'claim 2'\]$"):
        past.reuse(team, {"model": "claim 9"})
