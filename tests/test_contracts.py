"""Contract tests: every REGISTRY plug-in against its base class, and the event log."""

from __future__ import annotations

import dataclasses
import gzip
import json
import re
from datetime import datetime

import pytest

from ai_semi.config import load, merge
from ai_semi.context import EventLog, RunContext
from ai_semi.engineer import Engineer
from ai_semi.features import load_features
from ai_semi.interfaces import (
    Adapter,
    MaintenancePolicy,
    Method,
    Plugin,
    Ranker,
    Source,
)
from ai_semi.orchestrator import Orchestrator
from ai_semi.rankers import ThroughputRanker
from ai_semi.registry import ADAPTERS, REGISTRY
from ai_semi.types import SOURCES, Action, Decision, Request, Table

SHARED_COLUMNS = {"dataset", "kind", "group", "order", "label"}
PAYLOAD = {
    "start": {"entities", "sources"},
    "step": {"rows", "maintenance"},
    "leads": {"ranked"},
    "request": {
        "request_id",
        "kind",
        "entity_type",
        "entity_id",
        "p_real",
        "wafers_at_risk",
        "hold",
        "claim_id",
        "monitor_id",
        "resent",
    },
    "action": {"request_id", "kind", "entity_id", "until_h"},
    "verdict": {"request_id", "entity_id", "verdict"},
    "alarm": {"entity_id", "rule"},
    "threshold": {
        "alpha_before",
        "alpha_after",
        "wrong_in_window",
        "per_week",
        "by",
        "reason",
    },
}
RANKED = {"rank", "entity_id", "p_real", "wafers_at_risk", "hold", "claim_id"}
VERDICTS = {"repaired", "no_fault_found", "real_difference_not_tool_fault"}
MAX_SERIES_POINTS = 120


def plugins(base: type) -> list[type]:
    return [cls for cls in REGISTRY.values() if issubclass(cls, base)]


def test_registry_every_class_is_named_plugin_in_one_feature():
    owners = [f for f in load_features().values() for _ in f["plugins"]]
    named = [p for f in load_features().values() for p in f["plugins"]]
    assert len(named) == len(set(named)) == len(owners)
    for name, cls in REGISTRY.items():
        assert issubclass(cls, Plugin) and cls.name == name and name in named


@pytest.mark.parametrize("name", ADAPTERS)
def test_adapter_load_returns_shared_shape(tables, name):
    assert issubclass(REGISTRY[name], Adapter)
    table = tables[name]
    assert isinstance(table, Table) and len(table.frame) > 0
    assert SHARED_COLUMNS <= set(table.frame.columns)
    assert table.provenance


@pytest.mark.parametrize("role", ["etch", "after_clean", "dep", "maps", "sort"])
def test_role_table_has_its_documented_shape(tables, role):
    from ai_semi.types import ROLES

    table = tables[load("fab")["pools"]["roles"][role]]
    columns, extra = ROLES[role]
    assert set(columns) <= set(table.frame.columns), (role, table.name)
    assert set(extra) <= set(table.extra), (role, table.name)
    for key in {"sensors", "values"} & set(extra):  # columns the table lists
        listed = table.frame[table.extra[key]]
        assert len(listed.columns) and listed.dtypes.map(lambda d: d.kind == "f").all()
    if role == "after_clean":  # a fraction of depth, never rescaled
        assert table.frame["offset"].abs().max() < 0.05


def _source_contract(make_fab, folder):
    fab = make_fab(days=2.0)
    rows = fab.advance(20.0)
    assert fab.now_h() == pytest.approx(20.0)
    assert all(r.source in SOURCES and r.known_at_h <= fab.now_h() for r in rows)
    entities = fab.entities()
    assert {"id", "kind", "sister"} <= set(entities[0])
    fab.act(Action("hold", "etch_chamber", entities[-3]["id"], until_h=30.0))
    with pytest.raises(ValueError):
        fab.act(Action("teleport"))
    with pytest.raises(ValueError):
        fab.extend({"days": 1, "seed": 2, "scenario": "none"})
    fab.advance(100.0)
    assert fab.now_h() == pytest.approx(fab.horizon_h) == pytest.approx(48.0)
    assert fab.extend({"days": 1, "seed": 2, "scenario": "none"}) == pytest.approx(72.0)
    return fab.finish(folder)


@pytest.mark.parametrize(
    "name", [c.name for c in plugins(Source) if c.name != "source_process"]
)
def test_source_contract_in_child(name, make_fab, in_child, tmp_path):
    summary = in_child(_source_contract, make_fab, str(tmp_path))
    assert (tmp_path / "truth.json").exists() and (tmp_path / "wafers.parquet").exists()
    assert summary["horizon_h"] == pytest.approx(72.0)


@pytest.mark.parametrize("cls", plugins(Method))
def test_method_contract_step_state_load(cls, fab_rows):
    cfg = load("methods")
    other = merge(cfg, {"checker": {"window_h": 6.0}, "spc": {"ewma_lambda": 0.9}})
    method, twin = cls(cfg), cls(other)  # load restores the saved settings too, which
    # is why Job refuses a continued run with other settings
    for m in (method, twin):
        m.bind(RunContext("t", None, EventLog()))
    for hour, rows in enumerate(fab_rows[:40]):
        decision = method.step(hour + 1.0, rows)
        assert isinstance(decision, Decision) and decision.think_s >= 0
        assert all(
            isinstance(r, Request) and 0 <= r.p_real <= 1 for r in decision.requests
        )
    twin.load(method.state())
    for hour, rows in enumerate(fab_rows[40:60], start=41):
        assert method.step(hour, rows) == twin.step(hour, rows)


@pytest.mark.parametrize("arm", ["human", "agents"])
def test_method_load_of_an_older_save_adds_todays_new_attributes(arm):
    # Block 5, Nov 27: the SPC restored from block 4's state.pkl had no done_lots
    def spc(method):
        return method.parts["spc"] if arm == "human" else method.watch

    cfg = load("methods")
    old, restored = REGISTRY[arm](cfg), REGISTRY[arm](cfg)
    del spc(old).done_lots
    spc(old).lots["L1"] = [{"x_mean": 1.0}]
    restored.load(old.state())
    assert spc(restored).done_lots == {}
    assert spc(restored).lots == {"L1": [{"x_mean": 1.0}]}  # saved state still wins


@pytest.mark.parametrize("cls", [c for c in plugins(Ranker) if c.name != "wm2"])
def test_ranker_contract_orders_by_expected_loss(cls, fab_rows):
    """WM2Ranker loads torch: its contract runs in a child (test_wm2_ranker.py)."""
    ranker = cls(load("run")["ranker"])
    rows = [r for hour in fab_rows[:30] for r in hour]
    chambers = sorted({r.values["chamber_id"] for r in rows if r.source == "sensor"})
    requests = [
        Request("inspect", "etch_chamber", c, p)
        for c, p in zip(chambers, (0.2, 0.9, 0.5), strict=False)
    ]
    ranked = ranker.rank(30.0, list(requests), rows)
    assert sorted(id(r) for r in ranked) == sorted(id(r) for r in requests)
    losses = [r.p_real * r.wafers_at_risk for r in ranked]
    assert losses == sorted(losses, reverse=True) and all(
        r.wafers_at_risk >= 0 for r in ranked
    )
    twin = cls(load("run")["ranker"])  # a continued run's ranker
    twin.load(ranker.state())
    later = [r for hour in fab_rows[30:40] for r in hour]
    again = [dataclasses.replace(r) for r in requests]
    assert ranker.rank(40.0, requests, later) == twin.rank(40.0, again, later)


@pytest.mark.parametrize("cls", plugins(MaintenancePolicy))
def test_maintenance_contract_due_after_interval(cls):
    from types import SimpleNamespace

    import numpy as np

    policy = cls(load("fab")["maintenance"])
    interval = policy.next_interval(np.random.default_rng(1))
    assert interval > 0
    assert policy.due(
        SimpleNamespace(wafers_since_clean=interval, interval=interval), 0.0
    )
    assert not policy.due(SimpleNamespace(wafers_since_clean=0, interval=interval), 0.0)


def test_event_log_contract_fields_and_links(make_fab, tmp_path):
    events = EventLog(tmp_path)
    ctx = RunContext("spc", tmp_path / "spc", events)
    cfg = load("run")["orchestrator"] | {
        "wafer_cost_usd": 1000.0,
        "tool_hour_cost_usd": 300.0,
    }
    method = REGISTRY["spc"](load("methods"))
    loop = Orchestrator(
        make_fab(days=4.0),
        method,
        ThroughputRanker(load("run")["ranker"]),
        Engineer(load("run")["engineer"]),
        ctx,
        cfg,
    )
    loop.run()
    events.close()
    logged = EventLog.read(tmp_path / "events.jsonl")
    assert logged == events.events
    assert set(PAYLOAD) <= {e["kind"] for e in logged}, (
        "a 4-day SPC run logs every core kind"
    )
    requests = set()
    for e in logged:
        assert isinstance(e["t_h"], float) and e["arm"] == "spc" and e["source"]
        datetime.fromisoformat(e["wall_utc"])
        data = e["data"]
        assert PAYLOAD.get(e["kind"], set()) <= set(data), e
        assert len(data.get("series", {}).get("points", [])) <= MAX_SERIES_POINTS
        if e["kind"] == "request":
            requests.add(data["request_id"])
        if e["kind"] in ("action", "verdict"):
            assert data["request_id"] in requests
        if e["kind"] == "verdict":
            assert data["verdict"] in VERDICTS
        for item in data.get("ranked", []):
            assert RANKED <= set(item)
    with gzip.open(tmp_path / "rows.jsonl.gz", "rt") as handle:
        dumped = [json.loads(line) for line in handle]
    assert len(dumped) == events.row_count > 0
    assert sum(
        sum(e["data"]["rows"].values()) for e in logged if e["kind"] == "step"
    ) == len(dumped)


def test_event_log_rejects_bad_events(tmp_path):
    log = EventLog(tmp_path)
    with pytest.raises(ValueError):
        log.write({"t_h": 0.0, "arm": "a", "source": "s"})
    with pytest.raises(ValueError):
        log.write(
            {
                "t_h": 0.0,
                "arm": "a",
                "source": "s",
                "kind": "k",
                "data": {"x": "y" * 9000},
            }
        )
    with pytest.raises(FileExistsError):
        EventLog(tmp_path)
    log.write(
        {
            "t_h": 0.0,
            "arm": "a",
            "source": "s",
            "kind": "k",
            "data": {"x": float("nan")},
        }
    )
    assert EventLog.read(tmp_path / "events.jsonl")[0]["data"]["x"] is None


WRITERS = {  # the only modules that write files (design: EventLog, stores, Job, Truth)
    "context.py",
    "job.py",
    "arms.py",  # an arm's state.pkl at its end (split out of job.py)
    "fab/line.py",
    "fab/traces.py",  # each arm's append-only binary trace store
    "explorer.py",
    "agents/memory.py",
    "agents/llm.py",
    "agents/conversation.py",  # transcript.jsonl, kept word for word
    "agents/sandbox.py",
    "agents/sandbox_server.py",  # in the jail: a rerun puts its /tmp back
    "agents/kept.py",  # the record of the agents' code runs
    "agents/rerun.py",  # a rerun's staging folder and report
    "moves.py",  # a finished run's copy to the shared folder; the archive README
    "saves.py",  # each arm's day save and a stopped job's record
}
WRITE_CALLS = {"write_text", "write_bytes", "to_parquet", "to_pickle", "to_csv"}


def _writes(tree) -> bool:
    import ast

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name in WRITE_CALLS and (node.args or node.keywords):  # to_parquet(): bytes
            return True
        values = [*node.args[:2], *[k.value for k in node.keywords if k.arg == "mode"]]
        modes = [v.value for v in values if isinstance(v, ast.Constant)]
        modes = [m for m in modes if re.fullmatch(r"[rwaxbt+]{1,3}", str(m))]
        if name == "open" and any(set(m) & set("wax") for m in modes):
            return True  # (os.fdopen on a pipe is not a file)
    return False


def test_only_listed_modules_write_files():
    import ast

    from ai_semi.config import ROOT

    package = ROOT / "src" / "ai_semi"
    for path in package.rglob("*.py"):
        name = str(path.relative_to(package))
        if _writes(ast.parse(path.read_text())):
            assert name in WRITERS, f"{name} writes files"


# One contract for every model backend: the same reply,
# tool-call shape, token fields and llm_call event, whatever the harness path behind it
LLM_TOKENS = {"stub": "estimated", "ollama": "counted", "gemini": "estimated"}
LLM_CALL = {
    "name": "compare",
    "arguments": {
        "view": "depth",
        "column": "depth_resid",
        "entity_type": "etch_chamber",
    },
}
LLM_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "compare",
            "description": "Compare a column across entities",
            "parameters": {"properties": {"view": {"type": "string"}}},
        },
    }
]
LLM_MESSAGES = [
    {"role": "system", "content": "You are the search agent."},
    {"role": "user", "content": json.dumps({"trips": [LLM_CALL["arguments"]]})},
]
LLM_DOWN = [("ollama", False), ("gemini", False)]  # the stub has no transport


@pytest.fixture
def backend(request, tmp_path, monkeypatch):
    """A backend on a fake transport that answers ``LLM_CALL``, or stays down."""
    from test_agents import _FakeStreamProc, _model_server

    name, answers = request.param
    monkeypatch.delenv("LLM_REMOTE_URL", raising=False)
    agents, server = load("agents"), None
    quick = {"cache": False, "cache_dir": str(tmp_path), "retries": 0}
    quick["retry_wait_s"] = 0.0
    if name == "stub":
        llm = REGISTRY[name]({"rates": agents["llm"]["rates"]})
    elif name == "ollama":
        url = "http://127.0.0.1:9"
        if answers:
            body = {"message": {"content": "", "tool_calls": [{"function": LLM_CALL}]}}
            body |= {"prompt_eval_count": 120, "eval_count": 9, "done_reason": "stop"}
            server, _ = _model_server(200, json.dumps(body))
            url = f"http://127.0.0.1:{server.server_port}"
        llm = REGISTRY[name](agents["llm"] | quick | {"base_url": url})
    else:
        said = json.dumps({"text": "comparing depth", "tool_calls": [LLM_CALL]})
        usage = {"input_tokens": 900, "output_tokens": 30, "cache_read_tokens": 0}
        result = {"status": "SUCCESS", "response": said, "usage": usage}
        if not answers:
            result = {"status": "ERROR", "error": "agy exited"}
        low = {"used_5h": 0.1, "used_weekly": 0.1, "reset_5h": "", "reset_weekly": ""}
        turn = [{"event": "result", "result": result}]
        llm = REGISTRY[name](
            quick
            | {"usage_fn": lambda: low, "sleep_fn": lambda s: None}
            | {"popen_fn": lambda *a, **k: _FakeStreamProc([turn])}
        )
    llm.bind(RunContext("agents", None, EventLog()))
    llm.role = "search"
    yield llm
    llm.close()
    if server is not None:
        server.shutdown()


def test_llm_contract_every_backend_listed_with_its_token_kind():
    from ai_semi.interfaces import LLM

    assert {cls.name: cls.tokens for cls in plugins(LLM)} == LLM_TOKENS


@pytest.mark.parametrize("backend", [(n, True) for n in LLM_TOKENS], indirect=True)
def test_llm_contract_reply_tool_calls_and_tokens(backend):
    from ai_semi.types import Reply

    reply = backend.chat(LLM_MESSAGES, LLM_TOOLS)
    assert isinstance(reply, Reply) and isinstance(reply.text, str)
    assert reply.tool_calls == [LLM_CALL]
    tokens = (reply.prompt_tokens, reply.gen_tokens, reply.context_tokens)
    assert all(isinstance(n, int) and n > 0 for n in tokens), tokens
    assert reply.context_tokens == reply.prompt_tokens  # nothing carried (known = 0)
    rates = backend.rates
    seconds = tokens[0] / rates["prompt_tok_s"] + tokens[1] / rates["gen_tok_s"]
    assert reply.think_s == pytest.approx(seconds) and isinstance(reply.cache_key, str)
    (call,) = [e["data"] for e in backend.ctx.events.events if e["kind"] == "llm_call"]
    assert call == {
        "role": "search",
        "model": backend.model,
        "prompt_tokens": reply.prompt_tokens,
        "context_tokens": reply.context_tokens,
        "reply_tokens": reply.gen_tokens,
        "think_s": reply.think_s,
        "cache_key": reply.cache_key,
        "done_reason": call["done_reason"],
    }


@pytest.mark.parametrize("backend", LLM_DOWN, indirect=True)
def test_llm_contract_transport_down_stops_the_run(backend):
    from ai_semi.types import InfrastructureError

    with pytest.raises(InfrastructureError):
        backend.chat(LLM_MESSAGES, LLM_TOOLS)
    assert not [e for e in backend.ctx.events.events if e["kind"] == "llm_call"]
