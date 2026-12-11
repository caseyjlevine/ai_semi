"""The agent team on StubLLM and synthetic rows; budgets, tools, library, cases, LLM."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ai_semi.agents.agent import Agent, Budgets, grade
from ai_semi.agents.learning import monitor_trips
from ai_semi.agents.llm import OllamaLLM, StubLLM, json_call
from ai_semi.agents.memory import CaseMemory, Monitor, ToolLibrary
from ai_semi.agents.team import AgentTeam
from ai_semi.agents.tools import Claim, Compare, Review, SetThreshold
from ai_semi.config import load
from ai_semi.context import EventLog, RunContext
from ai_semi.methods.checker import Claim as Commitment
from ai_semi.methods.checker import Hypothesis
from ai_semi.orchestrator import lead_fields
from ai_semi.types import InfrastructureError, Row

CHAMBERS = [f"C{i}" for i in range(8)]


def fab_rows(shifts: list[tuple[float, float]], until_h: float, seed: int = 0):
    """Hourly lots of 2 wafers per chamber (tools of 2 chambers); C3's x_mean is
    shifted by 3 SD inside each (start, end) window."""
    rng, by_hour = np.random.default_rng(seed), []
    for hour in range(int(until_h)):
        rows = []
        for i, c in enumerate(CHAMBERS):
            lot = f"{c}.{hour}"
            on = c == "C3" and any(a <= hour < b for a, b in shifts)
            for slot in range(2):
                values = {"wafer_uid": f"{lot}.{slot}", "lot_id": lot, "chamber_id": c}
                values |= {"tool_id": f"T{i // 2}", "product": "p1", "end_h": hour}
                values |= {"x_mean": rng.normal() + (3.0 if on else 0.0)}
                rows.append(Row("sensor", float(hour), values))
            hist = {
                "lot_id": lot,
                "step": "etch",
                "chamber_id": c,
                "tool_id": f"T{i // 2}",
            }
            rows.append(Row("lot_history", float(hour), hist | {"move_out_h": hour}))
        by_hour.append(rows)
    return by_hour


def team(tmp_path=None, **team_cfg) -> AgentTeam:
    cfg = load("methods") | {"agents": load("agents", {"team": team_cfg})}
    method = AgentTeam(cfg)
    method.bind(RunContext("agents", tmp_path, EventLog()))
    return method


def kinds(method: AgentTeam) -> list[str]:
    return [e["kind"] for e in method.ctx.events.events]


def verdict(entity: str, t_h: float, what: str = "repaired") -> Row:
    values = {"chamber_id": entity, "kind": "engineer_verdict", "verdict": what}
    return Row("maintenance", t_h, values | {"request_id": 1, "tool_id": "T1"})


def test_team_stub_finds_shift_learns_and_monitor_catches_repeat(tmp_path):
    method = team(tmp_path)
    hours = fab_rows([(200, 300), (420, 520)], 520)
    leads_at, repeat_at = None, None
    for hour, rows in enumerate(hours, start=1):
        rows = rows + ([verdict("C3", 305.0)] if hour == 306 else [])
        decision = method.step(float(hour), rows)
        inspect = [r for r in decision.requests if r.kind == "inspect"]
        if leads_at is None and any(r.entity_id == "C3" for r in inspect):
            leads_at = hour
        if hour > 420 and any(r.entity_id == "C3" for r in inspect):
            repeat_at = repeat_at or hour
    found = kinds(method)
    assert 200 < leads_at < 300, leads_at
    for kind in ("wake", "tool_call", "claim", "review", "check", "llm_call"):
        assert kind in found, kind
    for kind in ("case_write", "library_promotion", "monitor_built", "monitor_trip"):
        assert kind in found, kind
    assert repeat_at is not None and repeat_at < 520
    events = method.ctx.events.events
    results = {e["data"]["result"] for e in events if e["kind"] == "tool_call"}
    assert "strong" in results and results <= {"ok", "no_evidence", "weak", "strong"}
    assert (tmp_path / "library" / "library.jsonl").exists()
    assert len((tmp_path / "cases" / "cases.jsonl").read_text().splitlines()) == 1
    assert "case_recall" in found  # the next wake recalled the case


def test_team_think_time_switch():
    on, off = team(), team(features=["monitors"])
    seconds = {"on": [], "off": []}
    for hour, batch in enumerate(fab_rows([], 30), start=1):
        seconds["on"].append(on.step(float(hour), batch).think_s)
        seconds["off"].append(off.step(float(hour), batch).think_s)
    assert seconds["on"][23] > 0 and set(seconds["off"]) == {0.0}  # sweep at 24 h


def test_budgets_pace_wakes_calls_and_scripts():
    cfg = load("agents")["budgets"] | {
        "trigger_wakes_per_week": 8,
        "scripts_per_run": 1,
    }
    budgets = Budgets(cfg)
    assert [budgets.trigger(0.0) for _ in range(3)] == [True, True, False]
    assert budgets.trigger(21.0)  # one refilled after 168 / 8 = 21 h
    budgets.start(0.0)
    assert all(budgets.refuse_call() == "" for _ in range(cfg["llm_calls_per_shift"]))
    assert budgets.refuse_call() == "llm calls per shift"
    budgets.start(24.0)
    assert budgets.refuse_call() == ""
    assert budgets.script() and not budgets.script()


def test_agent_guards_bad_tool_calls_and_logs_errors():
    method = team()
    agent = Agent("test", [Claim()], method.llm)
    out = agent._call(method, None, {"name": "teleport", "arguments": {}})
    assert out.startswith("error")
    bad = {
        "name": "claim",
        "arguments": {"view": "sensor", "column": "x", "direction": 0},
    }
    assert agent._call(method, Claim(), bad).startswith("error")
    calls = [e["data"] for e in method.ctx.events.events if e["kind"] == "tool_call"]
    assert [c["result"] for c in calls] == ["error", "error"]
    assert "error" not in kinds(
        method
    )  # one failure, one event (GPU MVP: logged twice)


def test_set_threshold_clips_to_rule_bounds():
    method = team()
    out = SetThreshold().call({"which": "checker", "alpha": 5.0, "reason": "r"}, method)
    assert method.rule.alpha == method.rule.cfg["alpha_max"] and "->" in out
    SetThreshold().call({"which": "watch", "alpha": 1e-6}, method)
    assert method.watch.rule.alpha == pytest.approx(1e-6)
    event = method.ctx.events.events[-1]
    assert event["kind"] == "threshold" and event["data"]["by"] == "agents"
    with pytest.raises(ValueError):
        SetThreshold().call({"which": "nothing", "alpha": 0.1}, method)


def commitment(entity: str, script: str = "", claim_id: int = 1) -> Commitment:
    hyp = Hypothesis("sensor", "x_mean", "etch_chamber", "chamber_id", entity, 1, 10.0)
    hyp = dataclasses.replace(hyp, script=script)
    claim = Commitment(claim_id, hyp, 20.0, 20.0, np.array([]), e_value=30.0)
    claim.windows = [{"z": 5.0}]
    return claim


def test_tool_library_promotes_dedups_and_reloads(tmp_path):
    log, library = (lambda *a, **k: None), ToolLibrary(tmp_path)
    library.promote(
        commitment("C3", "def value(f): return f.x_mean"), "x up", 30.0, log
    )
    library.promote(
        commitment("C5", "def value(f): return f.x_mean"), "x up", 40.0, log
    )
    library.promote(
        commitment("C1", "def value(f): return -f.x_mean"), "x dn", 50.0, log
    )
    top = library.top(5)
    assert [e["confirmations"] for e in top] == [2, 1]
    assert library.code(top[0]["name"]).startswith("def value")
    again = ToolLibrary(None, str(tmp_path))
    assert [e["key"] for e in again.top(5)] == [e["key"] for e in top]


def test_case_memory_one_case_per_verdict_nearest_first(tmp_path):
    log, cases = (lambda *a, **k: None), CaseMemory(tmp_path)
    cases.write(commitment("C3"), "repaired", 100.0, 50, log)
    other = commitment("C2")
    other.hyp = Hypothesis(
        "depth", "depth_resid", "etch_chamber", "chamber_id", "C2", 1, 5.0
    )
    cases.write(other, "no_fault_found", 120.0, 10, log)
    lines = cases.recall("etch_chamber", "sensor", "x_mean", 2)
    assert len(lines) == 2 and lines[0].startswith("C3 x_mean up")
    assert cases.recall("scanner", "sensor", "x_mean", 2) == []


def test_ollama_reads_cache_without_server(tmp_path):
    cfg = load("agents")["llm"] | {
        "cache_dir": str(tmp_path),
        "base_url": "http://127.0.0.1:9",
    }
    llm = OllamaLLM(cfg | {"retries": 0})
    messages = [{"role": "user", "content": "hi"}]
    body = {"model": llm.model, "messages": messages, "tools": []}
    body |= {"stream": False, "options": cfg["options"]}
    key = hashlib.blake2b(json.dumps(body, sort_keys=True).encode(), digest_size=12)
    reply = {"message": {"content": '{"tool": "compare", "arguments": {"view": "x"}}'}}
    (tmp_path / f"{key.hexdigest()}.json").write_text(
        json.dumps(reply | {"eval_count": 7})
    )
    tools = [{"function": {"name": "compare"}}]
    with pytest.raises(InfrastructureError):  # a miss, and no server: the run stops
        llm.chat(messages, tools)
    got = OllamaLLM(cfg | {"retries": 0}).chat(messages, [])
    assert got.gen_tokens == 7 and got.think_s > 0 and got.tool_calls == []
    assert json_call(reply["message"]["content"], {"compare"})[0]["name"] == "compare"


def test_stub_claims_strongest_finding():
    stub = StubLLM(load("agents")["llm"])
    finding = {"view": "sensor", "column": "x", "entity_type": "etch_chamber"}
    live = {"findings": [finding | {"entity_id": "C1", "since_h": 1.0, "z": -6.0}]}
    tools = [{"function": {"name": "claim"}}]
    reply = stub.chat([{"role": "user", "content": json.dumps(live)}], tools)
    assert reply.tool_calls[0]["arguments"]["direction"] == -1


def test_stores_carry_earlier_records_so_runs_chain(tmp_path):
    log = lambda *a, **k: None  # noqa: E731
    first, second, third = (tmp_path / n for n in ("a", "b", "c"))
    for folder in (first, second, third):
        folder.mkdir()
    ToolLibrary(first).promote(
        commitment("C3", "def value(f): return 1"), "w", 1.0, log
    )
    ToolLibrary(second, str(first)).promote(commitment("C1"), "x", 2.0, log)
    assert len(ToolLibrary(third, str(second)).records) == 2
    assert len((third / "library.jsonl").read_text().splitlines()) == 2
    assert ToolLibrary(None, str(tmp_path)).records == []  # no file there: empty
    with pytest.raises(ValueError, match="no store folder"):
        ToolLibrary(None, str(tmp_path / "missing"))


def test_grade_bands_tool_results_by_abs_z():
    assert grade(None) == "ok" and grade(1.99) == "no_evidence"
    assert grade(-2.0) == "weak" and grade(3.9) == "weak"
    assert grade(-4.0) == "strong" and grade(12.0) == "strong"


def test_ollama_remote_url_and_bearer_token_never_stored(tmp_path, monkeypatch):
    import http.server
    import threading

    from ai_semi.job import Job

    seen = []

    class Server(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 (the http.server name)
            seen.append(self.headers.get("Authorization"))
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"message": {"content": "ok"}, "eval_count": 3})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url, secret = f"http://127.0.0.1:{server.server_port}", "s3cr3t-token-xyz"
    monkeypatch.setenv("LLM_REMOTE_URL", url)
    monkeypatch.setenv("LLM_REMOTE_TOKEN", secret)
    run = tmp_path / "run"
    cfg = load("agents")["llm"] | {"cache_dir": str(run / "llm_cache")}
    llm = OllamaLLM(cfg)
    llm.bind(RunContext("agents", run, EventLog(run)))
    reply = llm.chat([{"role": "user", "content": "hi"}], [])
    llm.ctx.events.close()
    server.shutdown()
    assert reply.text == "ok" and seen == [f"Bearer {secret}"]
    provenance = Job({}, tmp_path).provenance({}, {})  # no job carried
    assert provenance["llm_url"] == url
    (run / "provenance.json").write_text(json.dumps(provenance))
    for path in run.rglob("*"):
        if path.is_file():
            assert secret.encode() not in path.read_bytes(), path
    assert secret not in json.dumps(llm.__dict__, default=str)


def test_wake_without_new_claims_still_runs_the_critic():
    method = team()
    for hour, rows in enumerate(fab_rows([], 25), start=1):
        method.step(float(hour), rows)
    roles = [
        e["data"]["role"] for e in method.ctx.events.events if e["kind"] == "llm_call"
    ]
    assert "search" in roles and "critic" in roles  # compute is no constraint


def test_review_keeps_or_rejects_a_claim_from_an_earlier_wake():
    method = team()
    method.checker.claims[1] = commitment("C1")
    method.checker.claims[2] = commitment("C2", claim_id=2)
    assert method.new_claims == []  # both were made before this wake
    assert Review().call({"claim_id": 1, "decision": "keep"}, method) == "claim 1: keep"
    Review().call({"claim_id": 2, "decision": "reject", "reason": "r"}, method)
    assert method.checker.claims[2].status == "rejected"
    for claim_id, decision in ((2, "keep"), (9, "keep"), (1, "maybe")):
        with pytest.raises(ValueError, match=r"accepted: \[1\]"):
            Review().call({"claim_id": claim_id, "decision": decision}, method)
    method.checker.claims[1].status = "accepted"  # listed to the critic too
    assert Review().call({"claim_id": 1, "decision": "keep"}, method) == "claim 1: keep"


def test_claim_and_compare_refuse_entities_the_view_does_not_name():
    method = team()
    for rows in fab_rows([], 12):
        method.tables.add(rows)
    method.now_h = 12.0
    base = {"view": "sensor", "column": "x_mean", "direction": 1, "since_h": 6.0}
    # sensor's tool_id is the etch tool, so dep_tool must not map to it
    for kind, entity in (("scanner", "S1"), ("dep_tool", "T1"), ("etch_chamber", "C9")):
        with pytest.raises(ValueError, match="entity"):
            Claim().call(base | {"entity_type": kind, "entity_id": entity}, method)
    with pytest.raises(ValueError, match="entity"):
        Compare().call(base | {"entity_type": "scanner"}, method)
    good = base | {"entity_type": "etch_chamber", "entity_id": "C3"}
    assert "committed" in Claim().call(good, method)


def _model_server(status: int, body: str):
    """A local HTTP server answering every POST with ``status`` and ``body``."""
    import http.server
    import threading

    hits = []

    class Server(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 (the http.server name)
            hits.append(1)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, hits


def test_dead_model_server_stops_the_run(tmp_path):
    llm = {"base_url": "http://127.0.0.1:9", "retries": 0, "cache_dir": str(tmp_path)}
    agents = load("agents", {"team": {"llm": "ollama"}, "llm": llm})
    method = AgentTeam(load("methods") | {"agents": agents})
    method.bind(RunContext("agents", None, EventLog()))
    with pytest.raises(InfrastructureError):  # GPU MVP: an HTTP failure was swallowed
        for hour, rows in enumerate(fab_rows([], 25), start=1):
            method.step(float(hour), rows)


def test_http_error_reply_keeps_its_body_is_cached_and_not_retried(tmp_path):
    server, hits = _model_server(500, '{"error": "cannot parse the tool call"}')
    cfg = load("agents")["llm"] | {"cache_dir": str(tmp_path), "retry_wait_s": 0.0}
    cfg |= {"base_url": f"http://127.0.0.1:{server.server_port}", "retries": 2}
    messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(RuntimeError, match="cannot parse the tool call"):
        OllamaLLM(cfg).chat(messages, [])
    server.shutdown()
    with pytest.raises(RuntimeError, match="cannot parse the tool call"):
        OllamaLLM(cfg).chat(messages, [])  # replayed from the cache
    assert hits == [1]


def test_reply_cut_off_at_num_predict_logs_done_reason_and_an_error(tmp_path):
    cfg = load("agents")["llm"] | {"cache_dir": str(tmp_path), "retries": 0}
    cfg |= {"base_url": "http://127.0.0.1:9"}
    llm, messages = OllamaLLM(cfg), [{"role": "user", "content": "hi"}]
    body = {"model": llm.model, "messages": messages, "tools": []}
    body |= {"stream": False, "options": cfg["options"]}
    key = hashlib.blake2b(json.dumps(body, sort_keys=True).encode(), digest_size=12)
    cut = {"message": {"content": ""}, "done_reason": "length", "eval_count": 2048}
    (tmp_path / f"{key.hexdigest()}.json").write_text(json.dumps(cut))
    llm.bind(RunContext("agents", None, EventLog()))
    llm.chat(messages, [])
    events = llm.ctx.events.events
    call = next(e["data"] for e in events if e["kind"] == "llm_call")
    assert call["done_reason"] == "length"  # GPU MVP run B: 10 turns ended silently
    assert [e["kind"] for e in events].count("error") == 1


def test_case_recall_uses_the_tripped_monitors_entity_type(monkeypatch):
    import types

    method, asked = team(), []
    monitor = types.SimpleNamespace(hyp=types.SimpleNamespace(entity_type="dep_tool"))
    method.monitors.items = [monitor]
    monkeypatch.setattr(method.cases, "recall", lambda *a: asked.append(a) or [])
    trip = {"monitor_id": 1, "entity_id": "D1", "view": "dep", "column": "x", "z": 5.0}
    method._wake("trip", [trip])
    assert asked[0][:3] == ("dep_tool", "dep", "x")


def test_wrong_length_script_result_names_the_lengths():
    method = team()
    method.run_code = lambda code, frame=None, **_: {"values": [1.0], "stdout": ""}
    hyp = Hypothesis("sensor", "x_mean", "etch_chamber", "chamber_id", "C1", 1, 1.0)
    frame = method.derive(
        dataclasses.replace(hyp, script="s"), pd.DataFrame({"a": [1, 2, 3]})
    )
    error = next(
        e["data"]["error"] for e in method.ctx.events.events if e["kind"] == "error"
    )
    assert frame["x_mean"].isna().all() and "1 values for 3 rows" in error


def test_auth_or_missing_model_errors_stop_the_run_and_are_not_cached(tmp_path):
    for status in (401, 403, 404):  # a wrong token or model: not the model's answer
        server, hits = _model_server(status, '{"error": "unauthorized"}')
        cfg = load("agents")["llm"] | {"cache_dir": str(tmp_path), "retry_wait_s": 0.0}
        cfg |= {"base_url": f"http://127.0.0.1:{server.server_port}", "retries": 1}
        with pytest.raises(InfrastructureError, match=str(status)):
            OllamaLLM(cfg).chat([{"role": "user", "content": "hi"}], [])
        server.shutdown()
        assert hits == [1, 1] and not list(tmp_path.glob("*.json"))


def test_connection_reset_mid_reply_is_retried(tmp_path):
    import http.server
    import threading

    hits = []

    class Server(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 (the http.server name)
            hits.append(1)
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"message": {"content": "ok"}, "eval_count": 3})
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode()[: 5 if len(hits) == 1 else None])

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cfg = load("agents")["llm"] | {"cache_dir": str(tmp_path), "retry_wait_s": 0.0}
    cfg |= {"base_url": f"http://127.0.0.1:{server.server_port}", "retries": 1}
    reply = OllamaLLM(cfg).chat([{"role": "user", "content": "hi"}], [])
    server.shutdown()
    assert reply.text == "ok" and hits == [1, 1]


def test_case_without_a_fault_records_nothing_caught_or_lost():
    # Rerun B: a no_fault_found lead was recalled 25 times as "after 75 h, 200 wafers"
    cases, logged = CaseMemory(None), []
    hyp = Hypothesis(
        "depth", "depth_resid", "etch_chamber", "chamber_id", "T1", -1, 8.0
    )
    claim = Commitment(1, hyp, 10.0, 80.0, np.array([]))
    for verdict in ("no_fault_found", "real_difference_not_tool_fault", "repaired"):
        cases.write(claim, verdict, 83.0, 200, lambda kind, **d: logged.append(d))
    caught = [(d["hours_to_catch"], d["wafers_lost"]) for d in logged]
    assert caught == [(None, 0), (None, 0), (75.0, 200)]
    lines = cases.recall("etch_chamber", "depth", "depth_resid", 3)
    assert [("wafers" in line, "after" in line) for line in lines] == [
        (False, False),
        (False, False),
        (True, True),
    ]


def test_reply_cap_leaves_room_to_reason_and_fits_the_context():
    options = load("agents")["llm"]["options"]
    longest_prompt = 4516  # tokens (evaluated + cached), rerun A 2d6b588dab83
    # Rerun: 28 test-role replies spent all 2,048 tokens thinking and said nothing
    assert options["num_predict"] >= 4 * 2048
    assert longest_prompt + options["num_predict"] <= options["num_ctx"]


@pytest.mark.parametrize("repair_first", [True, False])
def test_repair_and_verdict_in_one_step_still_learn_from_the_catch(repair_first):
    # MVP run A, 393.71 h: the repair row closed the claim before learn saw the verdict
    method = team()
    method.next_sweep_h = 1e9  # no wake in this step
    hyp = Hypothesis("sensor", "x_mean", "etch_chamber", "chamber_id", "C3", 1, 100.0)
    claim = Commitment(1, hyp, 100.0, 124.0, np.array([]))
    claim.status, claim.decided_h = "accepted", 124.0
    method.checker.claims[1] = claim
    values = {"chamber_id": "C3", "kind": "repair", "tool_id": "T1"}
    repair = Row("maintenance", 130.0, values | {"start_h": 130.0, "end_h": 134.0})
    rows = [repair, verdict("C3", 130.0)]
    method.step(130.0, rows if repair_first else rows[::-1])
    found = kinds(method)
    for kind in ("case_write", "library_promotion", "monitor_built"):
        assert kind in found, kind
    assert claim.status == "closed"


def test_watch_chart_starts_at_2_sigma_with_its_switch_and_moves_with_verdicts():
    from scipy.stats import norm

    assert team().watch.rule.alpha == pytest.approx(0.0027)  # off: Shewhart 3 sigma
    method = team(features=["watch_2sigma"])  # the agents' chart at 2 sigma
    assert method.watch.rule.alpha == pytest.approx(2 * norm.sf(2.0), rel=1e-3)
    method.next_sweep_h = 1e9
    method.watch.rule.begin(0.0)
    method.step(30.0, [verdict("C3", 20.0, "no_fault_found")] * 3)
    assert method.watch.rule.alpha < 0.0455  # the run's wrong inspections tighten it


def test_team_claim_bar_moves_with_wrong_inspections_from_the_first_claim(tmp_path):
    # The rule was updated but never begun, so the bar stayed
    import math

    method, cfg = team(tmp_path), load("methods")["threshold"]
    method.next_sweep_h, start = 1e9, method.rule.alpha  # no wakes: the rule alone
    for rows in fab_rows([], 12):
        method.tables.add(rows)
    method.step(12.0, [verdict("C3", 11.0, "no_fault_found")])  # before any claim
    hyp = Hypothesis("sensor", "x_mean", "etch_chamber", "chamber_id", "C1", 1, 8.0)
    assert method.checker.register(hyp, method.tables, 12.0, method.log)
    method.step(13.0, [])  # begun here: counting starts now (blocks 1-2 counted, idle)
    method.step(20.0, [verdict("C3", 19.0, "no_fault_found")])
    method.step(37.0, [])  # one period on: one wrong inspection in it
    target = cfg["target_per_week"] * cfg["period_h"] / 168.0
    assert method.rule.alpha == pytest.approx(
        start * math.exp(cfg["step"] * (target - 1))
    )
    (moved,) = [e["data"] for e in method.ctx.events.events if e["kind"] == "threshold"]
    assert moved["wrong_in_window"] == 1 and moved["alpha_after"] < start


def test_world_model_tool_wake_brief_and_uncertainty_metrology():
    from ai_semi.agents.tools import RequestMetrology, WorldModel

    class FakeWM2Ranker:
        def share_tables(self, tables):
            self.tables = tables

        def inspect_entity(self, now_h, entity_id, entity_type=""):
            if now_h < 20.0:
                return {"fitted": False}
            return {
                "fitted": True,
                "covered": True,
                "fitted_at_h": 24.0,
                "wafers_at_risk": 28.4,
                "out_of_spec_prob": 0.75,
                "hold_saved": 0.0,
                "reroute_2h_saved": 4.2,
                "reroute_12h_saved": 19.8,
                "wet_clean_saved": 8.1,
                "spread": 0.35,
                "prob_spread": 0.12,
                "n_pending": 3,
                "mean_p_fail": 0.42,
                "max_p_fail": 0.68,
                "top_lot": "C3.22",
                "blame": {"dep": 0.1, "litho": 0.05, "etch": 0.85, "gauge": 0.0},
                "note": "upstream dep T0",
            }

        def brief_summary(self, now_h, trips):
            return {
                "trips": {
                    t["entity_id"]: {
                        "wafers_at_risk": 28.4,
                        "out_of_spec_prob": 0.75,
                        "spread": 0.35,
                        "blame": "etch",
                    }
                    for t in trips
                },
                "top_risk": [
                    {
                        "entity_id": "C3",
                        "entity_type": "etch_chamber",
                        "wafers_at_risk": 28.4,
                        "spread": 0.35,
                        "blame": "etch",
                    }
                ],
                "pending_fail": [{"lot_id": "C3.22", "p_fail": 0.68}],
            }

        def pick_metrology_chamber(self, now_h, sensor):
            return "C5"

        def pick_metrology_wafers(self, now_h, chamber, sensor, recent, k):
            return recent["wafer_uid"].head(k).tolist()

    method = team()
    for h, batch in enumerate(fab_rows([(10, 30)], 26), start=1):
        method.tables.add(batch)
        method.now_h = float(h)
    assert (
        WorldModel().call({"entity_id": "C3"}, method) == "world model not fitted yet"
    )
    ranker = FakeWM2Ranker()
    method.set_ranker(ranker)
    assert "ranker" not in method.state()
    method.now_h = 10.0
    assert (
        WorldModel().call({"entity_id": "C3"}, method) == "world model not fitted yet"
    )
    method.now_h = 25.0
    out = WorldModel().call({"entity_id": "C3"}, method)
    assert "inspect_repair=28.4" in out and "reroute_2h=4.2" in out
    assert "blame: dep=0.10, litho=0.05, etch=0.85, gauge=0.00" in out
    met_out = RequestMetrology().call({"entity_id": "auto", "k": 2}, method)
    assert "C5." in met_out and method.metrology[-1].entity_id == "C5"

    seen_live = []
    orig_run = Agent.run
    Agent.run = lambda self, tm, live, extra: seen_live.append(live) or ("ok", 0.0)
    try:
        method._wake(
            "trip",
            [{"entity_id": "C3", "view": "sensor", "column": "x_mean", "z": 4.5}],
        )
    finally:
        Agent.run = orig_run
    assert seen_live[0]["trips"][0]["wm2"]["wafers_at_risk"] == 28.4
    assert seen_live[0]["wm2"]["pending_fail"] == [{"lot_id": "C3.22", "p_fail": 0.68}]


def test_claim_guards_reject_zero_baseline_since_h_and_unscoped_lag_scripts(tmp_path):
    method = team(tmp_path)
    for h, batch in enumerate(fab_rows([(20, 40)], 36), start=1):
        method.tables.add(batch)
        method.now_h = float(h)
    base = {
        "view": "sensor",
        "column": "x_mean",
        "entity_type": "etch_chamber",
        "entity_id": "C3",
        "direction": 1,
    }
    # 1. since_h = 0 leaves 0 baseline rows in [-168, 0) -> rejected with onset hint
    with pytest.raises(ValueError, match=r"0 baseline rows.*e\.g\. 12"):
        Claim().call(base | {"since_h": 0.0}, method)
    # 2. since_h = 1.0 has only 2 baseline rows (< min_n = 3) -> rejected
    with pytest.raises(ValueError, match=r"2 baseline rows on C3"):
        Claim().call(base | {"since_h": 1.0}, method)
    # 3. Unscoped .diff() / .rolling() across mixed chambers without groupby -> rejected
    for bad_op in (
        "def value(frame):\n    return frame['x_mean'].diff()",
        "def value(frame):\n    return frame['x_mean'].rolling(3).mean()",
    ):
        with pytest.raises(ValueError, match=r"groupby\('chamber_id'\)"):
            Claim().call(base | {"since_h": 12.0, "code": bad_op}, method)
    assert not method.checker.claims
    # 4. Scoped groupby('chamber_id') diff with valid since_h -> accepted!
    scoped = (
        "def value(frame):\n    return frame.groupby('chamber_id')['x_mean'].diff()"
    )
    out = Claim().call(base | {"since_h": 12.0, "code": scoped}, method)
    assert "committed" in out and len(method.checker.claims) == 1
    method.close()


def _usage_doc(
    rem_5h: float, rem_weekly: float, reset_5h: str = "2026-11-22T14:00:00Z"
) -> dict:
    return {
        "status": "SUCCESS",
        "command": {
            "name": "usage",
            "data": {
                "groups": [
                    {
                        "name": "Gemini Models",
                        "buckets": [
                            {
                                "id": "gemini-weekly",
                                "window": "weekly",
                                "remaining_fraction": rem_weekly,
                                "reset_time": "2026-11-29T00:39:42Z",
                            },
                            {
                                "id": "gemini-5h",
                                "window": "5h",
                                "remaining_fraction": rem_5h,
                                "reset_time": reset_5h,
                            },
                        ],
                    },
                    {
                        "name": "Claude and GPT models",
                        "buckets": [
                            {"id": "3p-5h", "window": "5h", "remaining_fraction": 0.01}
                        ],
                    },
                ]
            },
        },
    }


class _FakePipe(list):
    """Line-based stdout/stdin pipe without OS fd for deterministic stream tests."""

    def __init__(self, lines: list[str] | None = None) -> None:
        super().__init__(lines or [])
        self.written: list[str] = []
        self.closed = False

    def write(self, data: bytes | str) -> int:
        text = data.decode() if isinstance(data, bytes) else data
        self.written.append(text)
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> str:
        return self.pop(0) if self else ""

    def close(self) -> None:
        self.closed = True


class _FakeStreamProc:
    def __init__(self, turns: list[list[dict]]) -> None:
        self.turns = list(turns)
        self.stdin = _FakePipe()
        self.stdout = _FakePipe()
        self.stderr = _FakePipe()
        self.terminated = False

        orig_write = self.stdin.write

        def on_write(data: bytes | str) -> int:
            n = orig_write(data)
            if self.turns:
                for ev in self.turns.pop(0):
                    self.stdout.append(json.dumps(ev) + "\n")
            return n

        self.stdin.write = on_write  # type: ignore[method-assign]

    def poll(self) -> int | None:
        return 0 if self.terminated else None

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


def test_gemini_quota_pause_on_5h_and_weekly_resumes_and_adapts_frequency(
    tmp_path, capsys
):

    from ai_semi.agents.gemini import EMPTY_CWD, GeminiLLM, parse_usage
    from ai_semi.config import ROOT

    assert ROOT not in EMPTY_CWD.parents and ".trash" in EMPTY_CWD.parts
    parsed = parse_usage(json.dumps(_usage_doc(0.08, 0.85)))
    assert parsed["used_5h"] == pytest.approx(0.92)
    assert parsed["used_weekly"] == pytest.approx(0.15)

    # Sequence: transient error -> 5h at 92% -> mid-pause transient error ->
    # weekly at 91% (5h recovered to 50%) -> both healthy (5h=10%, weekly=20%)!
    snapshots = [
        OSError("wifi blip"),
        parse_usage(_usage_doc(0.08, 0.85)),
        ValueError("corrupt json"),
        parse_usage(_usage_doc(0.50, 0.09)),
        parse_usage(_usage_doc(0.90, 0.80)),
    ]
    usage_calls, sleeps = [], []

    def fake_usage():
        usage_calls.append(1)
        item = snapshots.pop(0) if snapshots else parse_usage(_usage_doc(0.90, 0.80))
        if isinstance(item, Exception):
            raise item
        return item

    procs: list[_FakeStreamProc] = []
    turn_reply = {
        "event": "result",
        "result": {
            "status": "SUCCESS",
            "response": '{"text": "all clear", "tool_calls": []}',
            "usage": {
                "input_tokens": 8800,
                "output_tokens": 20,
                "cache_read_tokens": 0,
            },
        },
    }

    def fake_popen(*args, **kwargs):
        proc = _FakeStreamProc([[turn_reply] for _ in range(10)])
        procs.append(proc)
        return proc

    cfg = {
        "cache": False,
        "cache_dir": str(tmp_path),
        "max_usage_frac": 0.90,
        "usage_check_every": 5,
        "poll_s": 5.0,
        "usage_fn": fake_usage,
        "sleep_fn": sleeps.append,
        "popen_fn": fake_popen,
    }
    llm = GeminiLLM(cfg)
    llm.bind(RunContext("agents", None, EventLog()))
    llm.role = "search"
    tools = [
        {
            "type": "function",
            "function": {"name": "compare", "description": "d", "parameters": {}},
        }
    ]
    # Pre-open an idle stream to verify pause closes open streams before sleeping!
    idle_proc = _FakeStreamProc([[turn_reply]])
    from ai_semi.agents.gemini import _AgyStream

    llm._streams["critic"] = _AgyStream("agy", llm.model, lambda *a, **k: idle_proc)
    assert idle_proc.poll() is None

    reply = llm.chat([{"role": "user", "content": "wake 1"}], tools)
    assert reply.text == "all clear"
    assert idle_proc.terminated  # closed before sleeping!
    assert len(sleeps) >= 4
    ev = llm.ctx.events.events
    pause_ev = [e["data"] for e in ev if e["kind"] == "quota_pause"]
    resume_ev = [e["data"] for e in ev if e["kind"] == "quota_resume"]
    assert len(pause_ev) == 1 and pause_ev[0]["used_5h"] == pytest.approx(0.92)
    assert pause_ev[0]["limit"] == pytest.approx(0.90)
    assert len(resume_ev) == 1 and resume_ev[0]["used_weekly"] == pytest.approx(0.20)
    # Pause sleep never inflates fab-clock think_s:
    assert reply.think_s < 2.0
    err_txt = capsys.readouterr().err
    assert "quota pause" in err_txt and "quota resume" in err_txt

    # Adaptive polling: at 20% used (< 80%), calls 1..4 skip /usage, call 5 checks!
    before_count = len(usage_calls)
    for i in range(4):
        llm.chat([{"role": "user", "content": f"msg {i}"}], [])
    assert len(usage_calls) == before_count  # skipped on calls 1, 2, 3, 4!
    # On call 5, return 82% used (>= 80% -> switches to every=1!)
    snapshots.append(parse_usage(_usage_doc(0.18, 0.50)))
    snapshots.append(parse_usage(_usage_doc(0.19, 0.50)))
    llm.chat([{"role": "user", "content": "msg 5"}], [])
    assert len(usage_calls) == before_count + 1 and llm.quota.every() == 1
    llm.chat([{"role": "user", "content": "msg 6"}], [])
    assert len(usage_calls) == before_count + 2  # checked immediately on next call!
    llm.close()


def test_gemini_stream_delta_harness_overhead_parsing_and_cache(tmp_path):
    from ai_semi.agents.gemini import GeminiLLM

    spawned: list[_FakeStreamProc] = []
    turn1 = [
        {
            "event": "step_update",
            "step_update": {
                "step_type": "agent_response",
                "state": "ACTIVE",
                "thinking_delta": "check depth first",
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_type": "agent_response",
                "state": "DONE",
                "usage": {
                    "input_tokens": 9600,
                    "output_tokens": 48,
                    "cache_read_tokens": 0,
                },
            },
        },
        {
            "event": "result",
            "result": {
                "status": "SUCCESS",
                "response": (
                    '```json\n{"text": "comparing depth", "tool_calls": '
                    '[{"name": "compare", "arguments": {"view": "depth"}}]}\n```'
                ),
                "usage": {"input_tokens": 9600, "output_tokens": 48},
            },
        },
    ]
    turn2 = [
        {
            "event": "step_update",
            "step_update": {
                "step_type": "agent_response",
                "state": "DONE",
                "usage": {
                    "input_tokens": 300,
                    "output_tokens": 24,
                    "cache_read_tokens": 9500,
                },
            },
        },
        {
            "event": "result",
            "result": {
                "status": "SUCCESS",
                "response": '{"text": "C3 shifted +4.8 sigma", "tool_calls": []}',
                "usage": {"input_tokens": 9900, "output_tokens": 72},
            },
        },
    ]

    def popen_fn(*args, **kwargs):
        proc = _FakeStreamProc([turn1, turn2])
        spawned.append(proc)
        return proc

    usage_hits = []
    cfg = {
        "cache": True,
        "cache_dir": str(tmp_path),
        "usage_fn": lambda: (
            usage_hits.append(1)
            or {"used_5h": 0.1, "used_weekly": 0.1, "reset_5h": "", "reset_weekly": ""}
        ),
        "sleep_fn": lambda s: None,
        "popen_fn": popen_fn,
    }
    llm = GeminiLLM(cfg)
    llm.role = "search"
    tools = [
        {
            "type": "function",
            "function": {"name": "compare", "description": "cmp", "parameters": {}},
        }
    ]
    msgs = [
        {"role": "system", "content": "You are search."},
        {"role": "user", "content": '{"now_h": 24.0}'},
    ]
    r1 = llm.chat(msgs, tools)
    assert len(spawned) == 1
    assert r1.text == "comparing depth" and r1.thinking == "check depth first"
    assert r1.tool_calls == [{"name": "compare", "arguments": {"view": "depth"}}]
    # ~8.6k CLI schema overhead was subtracted so context_tokens matches our prompt!
    assert r1.context_tokens < 500
    first_stdin = json.loads(spawned[0].stdin.written[0])["message"]["content"]
    assert "NEVER call Antigravity/IDE built-in tools" in first_stdin

    # Turn 2 appends assistant (with thinking) + tool output -> reuses stream!
    msgs2 = [
        *msgs,
        {
            "role": "assistant",
            "content": r1.text,
            "thinking": r1.thinking,
            "tool_calls": [{"function": r1.tool_calls[0]}],
        },
        {"role": "tool", "tool_name": "compare", "content": "C3 z=4.8"},
    ]
    llm.known = r1.context_tokens
    r2 = llm.chat(msgs2, tools)
    assert len(spawned) == 1  # SAME stream reused!
    second_stdin = json.loads(spawned[0].stdin.written[1])["message"]["content"]
    assert "[Tool result: compare]" in second_stdin
    assert "You are search." not in second_stdin  # system prompt NOT resent!
    assert r2.text == "C3 shifted +4.8 sigma" and r2.tool_calls == []
    assert 0 < r2.prompt_tokens < r2.context_tokens < 1000
    llm.close()
    assert spawned[0].terminated

    # Offline cache replay: zero subprocess spawns and zero /usage calls!
    replay_llm = GeminiLLM(
        cfg
        | {
            "usage_fn": lambda: (_ for _ in ()).throw(
                AssertionError("live usage called")
            ),
            "popen_fn": lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("live popen called")
            ),
        }
    )
    replay_llm.role = "search"
    c1 = replay_llm.chat(msgs, tools)
    assert (
        c1.text == r1.text
        and c1.tool_calls == r1.tool_calls
        and c1.thinking == r1.thinking
    )


def test_gemini_burst_429_recovers_and_non_quota_exhaustion_raises(tmp_path):
    from ai_semi.agents.gemini import GeminiLLM

    calls, sleeps = [], []

    def flaky_popen(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return _FakeStreamProc(
                [
                    [
                        {
                            "event": "result",
                            "result": {
                                "status": "ERROR",
                                "error": "HTTP 429 capacity exhausted",
                            },
                        }
                    ]
                ]
            )
        return _FakeStreamProc(
            [
                [
                    {
                        "event": "result",
                        "result": {
                            "status": "SUCCESS",
                            "response": '{"text": "recovered", "tool_calls": []}',
                            "usage": {"input_tokens": 8700, "output_tokens": 10},
                        },
                    }
                ]
            ]
        )

    base_cfg = {
        "cache": False,
        "cache_dir": str(tmp_path),
        "retries": 1,
        "retry_wait_s": 2.0,
        "usage_fn": lambda: {
            "used_5h": 0.2,
            "used_weekly": 0.2,
            "reset_5h": "",
            "reset_weekly": "",
        },
        "sleep_fn": sleeps.append,
    }
    llm = GeminiLLM(base_cfg | {"popen_fn": flaky_popen})
    llm.role = "search"
    tools = [
        {
            "type": "function",
            "function": {"name": "compare", "description": "d", "parameters": {}},
        }
    ]
    got = llm.chat([{"role": "user", "content": "hi"}], tools)
    assert got.text == "recovered" and len(calls) == 2 and sleeps == [2.0]
    llm.close()

    dead = GeminiLLM(
        base_cfg
        | {
            "popen_fn": lambda *a, **k: _FakeStreamProc(
                [
                    [
                        {
                            "event": "result",
                            "result": {"status": "ERROR", "error": "broken pipe"},
                        }
                    ]
                ]
            )
        }
    )
    dead.role = "search"
    with pytest.raises(InfrastructureError, match="broken pipe"):
        dead.chat([{"role": "user", "content": "hi"}], tools)


def test_claim_coerces_placeholder_script_names_when_not_in_library(tmp_path):
    method = team(tmp_path)
    for h, batch in enumerate(fab_rows([(20, 40)], 36), start=1):
        method.tables.add(batch)
        method.now_h = float(h)
    base = {
        "view": "sensor",
        "column": "x_mean",
        "entity_type": "etch_chamber",
        "entity_id": "C3",
        "direction": 1,
        "since_h": 12.0,
        "code": "def value(frame):\n    return frame['x_mean']",
    }
    for placeholder in ("value", "compare", "run_python"):
        out = Claim().call(base | {"script": placeholder}, method)
        assert "committed" in out or "already claimed" in out
    with pytest.raises(ValueError, match="not a library tool"):
        Claim().call((base | {"code": "", "script": "value"}), method)
    with pytest.raises(ValueError, match="not a library tool"):
        Claim().call(base | {"script": "nonexistent_lib_tool"}, method)
    method.close()


def test_per_role_wake_budget_role_tool_calls_and_mid_turn_tool_handoff():
    from ai_semi.interfaces import LLM
    from ai_semi.types import Reply

    class _ScriptedLLM(LLM):
        name = "stub"

        def __init__(self, cfg):
            self.model, self.rates, self.role = "stub", cfg["rates"]["stub"], ""
            self.seen_live: dict[str, dict] = {}
            self.turn_by_role: dict[str, int] = {}

        def chat(self, messages, tools, options=None):
            n = self.turn_by_role.get(self.role, 0) + 1
            self.turn_by_role[self.role] = n
            for m in messages:
                if m["role"] == "user":
                    self.seen_live[self.role] = json.loads(m["content"])
            if self.role == "search" and n == 1:
                # 3 compare calls when search cap = 2 -> 2 run, 3rd hits cap mid-turn!
                calls = [
                    {
                        "name": "compare",
                        "arguments": {
                            "view": "sensor",
                            "column": "x_mean",
                            "entity_type": "etch_chamber",
                            "window_h": 12.0,
                        },
                    }
                    for _ in range(3)
                ]
                return Reply("Probing C3 sensor...", calls, 450, 120)
            return Reply(f"{self.role} finished", [], 200, 50)

    from ai_semi.agents import team as team_mod

    orig_stub = team_mod.LLMS["stub"]
    team_mod.LLMS["stub"] = _ScriptedLLM
    try:
        acfg = load(
            "agents",
            {
                "budgets": {
                    "per_role_wake_budget": True,
                    "tokens_per_wake": 500,  # search exceeds 500 on turn 1 (570)!
                    "tool_calls_per_wake": 4,
                    "role_tool_calls": {"search": 2, "test": 4, "critic": 1},
                }
            },
        )
        method = AgentTeam(load("methods") | {"agents": acfg})
        method.bind(RunContext("agents", None, EventLog()))
        for h, batch in enumerate(fab_rows([(10, 40)], 30), start=1):
            method.tables.add(batch)
            method.now_h = float(h)
        method._wake(
            "trip",
            [{"entity_id": "C3", "view": "sensor", "column": "x_mean", "z": 5.1}],
        )
    finally:
        team_mod.LLMS["stub"] = orig_stub

    # 1. search ran 2 tool calls, 3rd was refused, AND test/critic were NOT starved!
    llm = method.llm
    assert llm.turn_by_role == {"search": 1, "test": 1, "critic": 1}
    tool_events = [
        e["data"] for e in method.ctx.events.events if e["kind"] == "tool_call"
    ]
    assert len(tool_events) == 2 and all(e["role"] == "search" for e in tool_events)
    # 2. search_said handed to test includes pre-call intent AND compare table!
    search_said = llm.seen_live["test"]["search_said"]
    assert "Probing C3 sensor..." in search_said and "C3" in search_said
    assert "statistic" in search_said

    # 3. Also check refuse_call() mid-turn handoff (tokens_per_wake hit after tool runs)
    class _TokenCapLLM(LLM):
        name = "stub"

        def __init__(self, cfg):
            self.model, self.rates, self.role = "stub", cfg["rates"]["stub"], ""

        def chat(self, messages, tools, options=None):
            call = {
                "name": "compare",
                "arguments": {
                    "view": "sensor",
                    "column": "x_mean",
                    "entity_type": "etch_chamber",
                    "window_h": 12.0,
                },
            }
            return Reply("Initial intent", [call], 600, 100)

    t2 = team()
    for h, batch in enumerate(fab_rows([(10, 40)], 30), start=1):
        t2.tables.add(batch)
        t2.now_h = float(h)
    t2.budgets.cfg = t2.budgets.cfg | {"tokens_per_wake": 500}
    t2.budgets.start(30.0)
    ag = Agent("search", [Compare()], _TokenCapLLM(t2.acfg["llm"]))
    said_txt, _ = ag.run(t2, {"now_h": 30.0}, [])
    assert "Initial intent" in said_txt and "C3" in said_txt


def _delta(text: str, state: str = "RUNNING", **usage) -> dict:
    step = {"step_type": "agent_response", "state": state, "text_delta": text}
    return {
        "event": "step_update",
        "step_update": step | ({"usage": usage} if usage else {}),
    }


def _gemini(tmp_path, popen_fn) -> Any:
    from ai_semi.agents.gemini import GeminiLLM

    usage = {"used_5h": 0.1, "used_weekly": 0.1, "reset_5h": "", "reset_weekly": ""}
    cfg = {"cache": False, "cache_dir": str(tmp_path), "usage_fn": lambda: usage}
    llm = GeminiLLM(cfg | {"sleep_fn": lambda s: None, "popen_fn": popen_fn})
    llm.role = "compact"
    return llm


def test_agy_compact_reply_is_stopped_past_the_cap_and_its_process_killed(tmp_path):
    # agy has no output-token setting (1.5.18), so the reader stops
    # the reply once its text passes num_predict tokens (4 characters a token)
    procs = []

    def popen_fn(cmd, **kwargs):
        chunks = [_delta("y" * 4000) for _ in range(10)]  # 10,000 tokens in all
        procs.append(_FakeStreamProc([chunks + [{"event": "result", "result": {}}]]))
        return procs[-1]

    llm = _gemini(tmp_path, popen_fn)
    msgs = [{"role": "system", "content": "Compact."}, {"role": "user", "content": "x"}]
    reply = llm.chat(msgs, [], {"num_predict": 2500})
    assert reply.cut and len(reply.text) == 12_000  # stopped at the third delta
    assert len(procs) == 1 and procs[0].terminated  # agy killed mid-reply, not retried
    assert len(procs[0].stdout) == 8  # the rest of the reply was never read


def test_agy_compact_reply_under_the_cap_is_whole_and_counts_no_thinking(tmp_path):
    procs = []

    def popen_fn(cmd, **kwargs):
        usage = {"input_tokens": 9000, "output_tokens": 2600, "thinking_tokens": 2000}
        done = _delta("C3 shifted up.", "DONE", **usage)
        result = {"status": "SUCCESS", "response": "C3 shifted up.", "usage": usage}
        procs.append(_FakeStreamProc([[done, {"event": "result", "result": result}]]))
        return procs[-1]

    llm = _gemini(tmp_path, popen_fn)
    msgs = [{"role": "system", "content": "Compact."}, {"role": "user", "content": "x"}]
    reply = llm.chat(msgs, [], {"num_predict": 2500})
    assert not reply.cut and reply.text == "C3 shifted up." and reply.gen_tokens == 600
    sent = json.loads(procs[0].stdin.written[0])["message"]["content"]
    assert "FAB AGENT TEXT-JSON PROTOCOL" not in sent  # plain text: no tool protocol
    assert procs[0].terminated  # one turn: the process is closed after it


def test_agy_compact_streams_large_prompt_over_stdin_and_subtracts_thinking(tmp_path):
    from ai_semi.agents.conversation import failure

    usage = {"input_tokens": 58000, "output_tokens": 20420, "thinking_tokens": 17500}
    usage |= {"cache_read_tokens": 0}
    summary = "C3 x_mean shifted up at 18h; repaired at 430h."
    step = _delta("", "DONE", **usage)
    step["step_update"]["thinking_delta"] = "deep reasoning"
    result = {"status": "SUCCESS", "response": summary, "usage": usage}
    seen: list[tuple[list[str], _FakeStreamProc]] = []

    def popen_fn(cmd, **kwargs):
        seen.append(
            (cmd, _FakeStreamProc([[step, {"event": "result", "result": result}]]))
        )
        return seen[-1][1]

    llm = _gemini(tmp_path, popen_fn)
    llm.model = "gemini-3.8-flash-medium"
    huge_history = "x" * 200_000  # > Linux MAX_ARG_STRLEN (131,072 bytes)!
    msgs = [
        {"role": "system", "content": "Compact role."},
        {"role": "user", "content": huge_history},
    ]
    reply = llm.chat(msgs, [], {"num_predict": 16384})
    ((cmd, proc),) = seen
    assert "-p" not in cmd and all(len(arg) < 120 for arg in cmd)
    sent_obj = json.loads(proc.stdin.written[0])
    assert (
        sent_obj["event"] == "user" and huge_history in sent_obj["message"]["content"]
    )
    # 20,420 output - 17,500 thinking = 2,920 visible summary tokens (< 16,384 cap!)
    assert reply.gen_tokens == 2920 and reply.text == summary and not reply.cut
    assert reply.thinking == "deep reasoning"
    assert failure(reply, 16384, 6553) == ""


def test_critic_sees_each_checked_windows_evidence_and_has_a_data_tool(monkeypatch):
    """The critic gets each claim's checked windows (dates, rows, z,
    evidence), its null size and the hours left, plus the test role's data tools."""
    from test_fixed_script import sensor_rows

    method, seen = team(), {}
    method.tables.add(sensor_rows({"C3": 3.0}, 0.0, 280.0))
    hyp = Hypothesis("sensor", "x_mean", "etch_chamber", "chamber_id", "C3", 1, 200.0)
    claim = method.checker.register(hyp, method.tables, 220.0, lambda *a, **k: None)
    method.checker.evaluate(method.tables, 270.0, 0.05, lambda *a, **k: None)
    method.now_h = 270.0

    def recorder(role: str):
        def run(team, live, extra):
            seen[role] = live
            return "", 0.0

        return run

    for agent in method.agents:
        monkeypatch.setattr(agent, "run", recorder(agent.role))
    method._wake("sweep", [])
    critic = next(a for a in method.agents if any(t.name == "review" for t in a.tools))
    assert {"compare", "run_python"} <= {t.name for t in critic.tools}
    (shown,) = [c for c in seen[critic.role]["claims"] if c["claim_id"] == 1]
    assert [set(w) for w in shown["windows"]] == [{"from_h", "to_h", "n", "z", "e"}] * 2
    assert shown["windows"][0]["from_h"] == 220.0 and shown["windows"][0]["n"] == 48
    assert shown["null_n"] == len(claim.null)
    assert shown["expires_in_h"] == pytest.approx(220.0 + 120.0 - 270.0)
    assert "windows" not in seen["search"]["claims"][0]  # other roles: as before


def test_pre_nov_22_claim_restored_and_checked_under_todays_checker():
    """A continued run's saved claims and checker predate Nov 22: no max_open_h in
    the checker's settings, no expiry clock, windows without n or null_n. This run's
    checker settings win on restore (every arm with a checker), and the old claims are
    checked and briefed as today's."""
    from test_fixed_script import sensor_rows

    from ai_semi.agents.learning import brief
    from ai_semi.job import restore
    from ai_semi.methods.fixed_script import FixedScript
    from ai_semi.methods.human import Human

    quiet = lambda *a, **k: None  # noqa: E731
    old = team()
    old.tables.add(sensor_rows({"C3": 3.0}, 0.0, 330.0))
    hyp = Hypothesis("sensor", "x_mean", "etch_chamber", "chamber_id", "C3", 1, 200.0)
    old.checker.register(hyp, old.tables, 220.0, quiet)
    old.checker.evaluate(old.tables, 245.0, 0.05, quiet)
    state = old.state()
    del state["checker"].cfg["max_open_h"]  # shared with state["cfg"], as recorded
    (claim,) = state["checker"].claims.values()
    del claim.__dict__["clock_h"]
    claim.windows = [
        {k: w[k] for k in w if k not in ("n", "null_n")} for w in claim.windows
    ]
    null_before = len(claim.null)
    today = load("methods")["checker"]
    new = team()
    restore(new, state, today)
    assert new.checker.cfg["max_open_h"] == today["max_open_h"]
    new.checker.evaluate(new.tables, 330.0, 0.05, quiet)
    (claim,) = new.checker.claims.values()
    assert len(claim.null) > null_before and claim.windows[-1]["n"] > 0
    assert brief(claim, new.checker, 330.0)["windows"][0]["n"] is None
    for cls in (FixedScript, Human):  # the human arm holds the script's checker
        method = cls(load("methods"))
        saved = method.state()
        recorded = (saved.get("parts") or {}).get("fixed_script") or saved
        recorded = (
            recorded["checker"] if isinstance(recorded, dict) else recorded.checker
        )
        del recorded.cfg["max_open_h"]
        restore(method, saved, today)
        assert method.checker.cfg["max_open_h"] == today["max_open_h"], cls.name


def test_model_claim_is_fitted_once_at_claim_time_and_kept_out_of_the_library(
    tmp_path,
):
    # A model refitted on the lots it is checked on voids the checker's bound
    hours = fab_rows([(6, 12)], 20)
    off, method = (
        team(tmp_path / "off"),
        team(tmp_path / "on", features=["model_claims"]),
    )
    for m in (off, method):
        m.acfg["sandbox"] = m.acfg["sandbox"] | {"preload": []}  # fast: no torch here
        for rows in hours[:12]:
            m.tables.add(rows)
        m.now_h = 12.0
    model = (
        "def fit(tables):\n    return {'n': float(len(tables['sensor']))}\n"
        "def value(frame, state):\n    return frame.x_mean + state['n']"
    )
    args = {"view": "sensor", "column": "fitted", "entity_type": "etch_chamber"}
    args |= {"entity_id": "C3", "direction": 1, "since_h": 6.0, "code": model}
    try:
        with pytest.raises(ValueError, match="state"):  # feature off: never fitted
            Claim().call(args, off)
        assert "committed" in Claim().call(args, method)
        (claim,) = method.new_claims
        assert claim.hyp.state and len(claim.null) == 0  # its null: windows after fit
        for rows in hours[12:]:
            method.tables.add(rows)
        frame = method.checker.frame(claim.hyp, method.tables, method.derive)
        assert len(frame) == 20 * 16
        assert np.allclose(frame["fitted"] - frame["x_mean"], 12 * 16)  # not refitted
        logged = [e["data"] for e in method.ctx.events.events if e["kind"] == "claim"]
        statistic = {"kind": "statistic", "class": None, "gpu": False}
        assert logged[-1]["model"] == statistic  # reported apart
        claim.status, claim.decided_h = "accepted", method.now_h
        (lead,) = method._leads()
        assert lead_fields(lead, False)["model"] is True
    finally:
        off.close(), method.close()
    library = ToolLibrary(tmp_path / "library")
    library.promote(claim, "a model", 20.0, lambda *a, **k: None)
    assert library.entries() == {}


def test_monitor_from_a_model_claim_opens_claims_that_keep_its_fitted_state(
    monkeypatch,
):
    # Without it value(frame, state) fails at every check
    method = team()
    hyp = Hypothesis("sensor", "fitted", "etch_chamber", "chamber_id", "C3", 1, 10.0)
    model = dataclasses.replace(hyp, script="def fit(t): ...", state="U1RBVEU=")
    method.monitors.items = [Monitor(1, model, ["C3", "C5"])]
    trip = {"monitor_id": 1, "entity_id": "C5", "since_h": 20.0, "z": 5.0}
    monkeypatch.setattr(method.monitors, "check", lambda *args: [trip])
    monitor_trips(method, 30.0)
    (opened,) = method.checker.claims.values()
    assert opened.hyp.entity_id == "C5" and opened.hyp.state == model.state
    plain = [e["data"] for e in method.ctx.events.events if e["kind"] == "claim"]
    assert plain[-1]["model"] == {"kind": "unknown", "class": None, "gpu": None}
