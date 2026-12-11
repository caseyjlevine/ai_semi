"""Carried conversations, the compact agent and the transcript, and the
thinking passed back within a tool chain."""

from __future__ import annotations

import json

import pytest
from test_agents import fab_rows

from ai_semi.agents import team as team_module
from ai_semi.agents.agent import fixed_text
from ai_semi.agents.conversation import (
    CHARS_PER_TOKEN,
    Conversation,
    estimate,
    failure,
    render,
    role_window,
)
from ai_semi.agents.llm import StubLLM, charge
from ai_semi.agents.team import AgentTeam
from ai_semi.config import load
from ai_semi.context import EventLog, RunContext
from ai_semi.types import Reply

SMALL = {"num_ctx": 40000, "num_predict": 400}  # fills fast, has room to compact
TINY = {"num_ctx": 4000, "num_predict": 400}  # no room for the compact call
# Both are sized for a 10% summary. At 20% a window as large as the
# server's never has room after 80% fills it; block 2b's does (last test below).
TEN = {"compact_to": 0.1}
CARRIED = ["monitors", "tool_library", "case_memory", "think_time", "carried_context"]


class Recorder(StubLLM):
    """The stub, recording every request; scripted replies for the compact role and
    a thinking reply with a tool call for ``think_role``."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.requests: list[tuple[str, list[dict], dict]] = []
        self.summary: str | Reply | Exception | list = (
            "C3 is suspect since 200 h; claim 1 open."
        )
        self.think_role, self.thought = "", False

    def chat(self, messages, tools, options=None):
        self.requests.append((self.role, json.loads(json.dumps(messages)), options))
        if self.role == "compact":
            item = (
                self.summary.pop(0) if isinstance(self.summary, list) else self.summary
            )
            if isinstance(item, Exception):
                raise item
            if isinstance(item, Reply):  # e.g. cut off
                return charge(self, item, self.rates, self.role)
            reply = Reply(item, [], estimate(messages), len(item) // 4)
            return charge(self, reply, self.rates, self.role)
        if self.role == self.think_role and not self.thought:
            self.thought = True
            call = {"name": "compare", "arguments": {"view": "depth"}}
            reply = Reply("", [call], 100, 50, thinking="look at depth first")
            return charge(self, reply, self.rates, self.role)
        return super().chat(messages, tools, options)


def make(
    monkeypatch, tmp_path=None, features=CARRIED, options=None, team_over=None
) -> AgentTeam:
    monkeypatch.setitem(team_module.LLMS, "stub", Recorder)
    window = {"num_ctx": 131072} if "carried_context" in features else {}
    team_cfg = {"features": features} | (team_over or {})
    over = {"team": team_cfg, "llm": {"options": options or window}}
    cfg = load("methods") | {"agents": load("agents", over)}
    method = AgentTeam(cfg)
    method.bind(RunContext("agents", tmp_path, EventLog()))
    return method


def run_hours(method: AgentTeam, until_h: int) -> None:
    for hour, rows in enumerate(fab_rows([(10, 100)], until_h), start=1):
        method.step(float(hour), rows)


def firsts(method: AgentTeam, role: str) -> list[list[dict]]:
    """Each wake's first request of ``role``: one after every brief."""
    out, seen = [], set()
    for who, messages, _ in method.llm.requests:
        brief = len([m for m in messages if m["role"] == "user"])
        if (
            who == role
            and (brief, len(out)) not in seen
            and messages[-1]["role"] == "user"
        ):
            seen.add((brief, len(out)))
            out.append(messages)
    return out


def lines(tmp_path) -> list[dict]:
    with (tmp_path / "transcript.jsonl").open() as handle:
        return [json.loads(line) for line in handle]


def events(method: AgentTeam, kind: str) -> list[dict]:
    return [e["data"] for e in method.ctx.events.events if e["kind"] == kind]


def test_second_wake_request_holds_the_first_wake_and_charges_only_new_tokens(
    monkeypatch,
):
    method = make(monkeypatch)
    run_hours(method, 49)  # sweeps at 24 h and 48 h
    first, second = firsts(method, "search")[:2]
    assert second[: len(first)] == first  # wake 1's brief, as sent
    replies = [m for m in second if m["role"] == "assistant"]
    assert (
        replies and second[-1]["role"] == "user"
    )  # wake 1's reply, then wake 2's brief
    calls = [e for e in events(method, "llm_call") if e["role"] == "search"]
    assert calls[-1]["prompt_tokens"] < calls[-1]["context_tokens"]


def test_switch_off_each_wake_starts_from_instructions_and_brief(monkeypatch):
    method = make(monkeypatch, features=CARRIED[:-1])
    run_hours(method, 49)
    for role in ("search", "test", "critic"):
        starts = [m for who, m, _ in method.llm.requests if who == role and len(m) == 2]
        assert len(starts) >= 2  # one per wake
        assert all([m["role"] for m in s] == ["system", "user"] for s in starts)
    assert all(
        e["prompt_tokens"] == e["context_tokens"] for e in events(method, "llm_call")
    )
    assert method.talks == {}


def test_thinking_goes_back_within_a_tool_chain_and_is_dropped_after(monkeypatch):
    for features in (CARRIED[:-1], CARRIED):
        method = make(monkeypatch, features=features)
        method.llm.think_role = "search"
        run_hours(method, 49)
        search = [m for who, m, _ in method.llm.requests if who == "search"]
        after_call = next(m for m in search if m[-1]["role"] == "tool")
        assert (
            after_call[-2]["thinking"] == "look at depth first"
        )  # harmony: tool calls
        later = search[search.index(after_call) + 1 :]
        assert later and not any("thinking" in m for msgs in later for m in msgs)


def fill(talk: Conversation, method: AgentTeam, below: bool) -> None:
    """Briefs (one wake each) up to just below, or at, 80% of the role window."""
    limit = 0.8 * role_window(method.acfg)
    brief = {"role": "user", "content": "x" * 3000}
    for _ in range(100):
        talk.begin(dict(brief), method)
        if talk.size() >= limit:
            break
        assert talk.fit(method) == 0.0 and not events(method, "compact")  # below 80%
    else:
        raise AssertionError(f"never reached 80%: {talk.size()} of {limit} tokens")
    if below:  # one wake fewer: the last brief pushed it to 80%
        talk.messages.pop()
        talk.starts.pop()
        assert talk.size() < limit


@pytest.mark.parametrize("below", [True, False])
def test_compaction_triggers_at_80_percent_and_not_below(monkeypatch, below):
    method = make(monkeypatch, options=SMALL)
    talk = method.talks["test"]
    fill(talk, method, below)
    talk.fit(method)
    assert bool(events(method, "compact")) is not below


def test_summary_replaces_the_history_and_the_next_request_fits(monkeypatch, tmp_path):
    method = make(monkeypatch, tmp_path, options=SMALL, team_over=TEN)
    talk = method.talks["test"]
    fill(talk, method, below=False)
    current = talk.messages[-1]
    talk.fit(method)
    system, summary, brief = talk.messages
    assert system["role"] == "system" and brief is current
    assert summary["content"].endswith(method.llm.summary)
    (event,) = events(method, "compact")
    window = SMALL["num_ctx"]
    assert (
        event["ok"] and event["tokens_after"] < 0.8 * window <= event["tokens_before"]
    )
    assert talk.size() + SMALL["num_predict"] <= SMALL["num_ctx"]
    role, request, options = method.llm.requests[-1]
    assert role == "compact" and len(request) == 2  # a clean start: text, conversation
    assert request[0]["content"].startswith("You compact one agent's conversation")
    assert "Role: test." in request[1]["content"] and options["num_predict"] > 400
    compact = [line for line in lines(tmp_path) if "compact" in line]
    assert compact[0]["compact"]["in"] == request


def test_compaction_has_room_when_the_server_counts_4_characters_a_token(monkeypatch):
    method = make(monkeypatch, options=SMALL, team_over=TEN)
    talk = method.talks["test"]
    while talk.size() < 0.8 * SMALL["num_ctx"]:  # the server's count anchors the size
        talk.begin({"role": "user", "content": "x" * 3000}, method)
        chars = sum(len(json.dumps(m)) for m in talk.messages)
        talk.seen(Reply("", context_tokens=chars // 4))
    talk.fit(method)
    (event,) = events(method, "compact")
    assert event["ok"], events(method, "error")


@pytest.mark.parametrize(
    ("summary", "options", "why"),
    [
        ("", SMALL, "empty summary"),
        ("y" * 20000, SMALL, "over 4000"),  # 5,000 tokens against 10% of 40,000
        (Reply("partial", [], 0, 10**6), SMALL, "cut off"),
        (RuntimeError("LLM server answered HTTP 500"), SMALL, "HTTP 500"),
        ("fine", TINY, "no room to compact"),
    ],
)
def test_failed_compaction_keeps_the_newest_wakes_and_logs_an_error(
    monkeypatch, tmp_path, summary, options, why
):
    method = make(monkeypatch, tmp_path, options=options, team_over=TEN)
    method.llm.summary = summary
    talk = method.talks["test"]
    fill(talk, method, below=False)
    before = list(talk.messages)
    talk.fit(method)
    (event,) = events(method, "compact")
    assert not event["ok"] and event["fallback"] == "trim"
    (error,) = events(method, "error")
    assert error["tool"] == "compact" and why in error["error"]
    kept = talk.messages[1:]
    assert kept == before[-len(kept) :] and len(kept) < len(before) - 1
    limit = method.acfg["team"]["compact_to"] * options["num_ctx"]
    assert estimate(kept[:-1]) <= limit < estimate(before[-len(kept) - 1 : -1])
    written = [line["message"] for line in lines(tmp_path) if "message" in line]
    assert written == before  # nothing is lost: every message is on disk


def test_transcript_holds_every_message_in_order_with_thinking(monkeypatch, tmp_path):
    method = make(monkeypatch, tmp_path)
    method.llm.think_role = "test"
    run_hours(method, 49)
    for role in ("search", "test", "critic"):
        mine = [line for line in lines(tmp_path) if line["role"] == role]
        assert [line["n"] for line in mine] == list(range(len(mine)))
        sent = [
            {k: v for k, v in line["message"].items() if k != "thinking"}
            for line in mine
        ]
        held = [
            {k: v for k, v in m.items() if k != "thinking"}
            for m in method.talks[role].messages
        ]
        assert sent == held
    thoughts = [line["message"].get("thinking") for line in lines(tmp_path)]
    assert "look at depth first" in thoughts


def test_transcript_is_written_with_the_switch_off(monkeypatch, tmp_path):
    method = make(monkeypatch, tmp_path, features=CARRIED[:-1])
    run_hours(method, 25)
    written = [(line["role"], line["message"]["role"]) for line in lines(tmp_path)]
    assert ("search", "system") in written and ("critic", "assistant") in written


def test_continued_run_carries_the_conversation(monkeypatch, tmp_path):
    first = make(monkeypatch, tmp_path / "a")
    run_hours(first, 25)
    held = json.loads(json.dumps(first.talks["search"].messages))
    second = make(monkeypatch, tmp_path / "b")
    second.load(first.state())
    for hour, rows in enumerate(fab_rows([], 49)[25:], start=26):
        second.step(float(hour), rows)
    request = firsts(second, "search")[0]
    assert request[: len(held)] == held
    numbers = [line["n"] for line in lines(tmp_path / "b") if line["role"] == "search"]
    assert numbers[0] == len(held)  # the transcript carries on where run A's stopped


def test_carried_context_refuses_a_window_without_room_for_80_percent_and_a_reply(
    monkeypatch,
):
    with pytest.raises(ValueError, match="num_ctx >= 40960"):
        make(monkeypatch, options={"num_ctx": 16384, "num_predict": 8192})


def test_separated_window_triggers_at_role_window_caps_predict_and_sets_think(
    monkeypatch, tmp_path
):
    team_over = {"window": 40000, "compact_predict": 16384, "compact_think": "low"}
    server = {"num_ctx": 131072, "num_predict": 8192}
    method = make(monkeypatch, tmp_path, options=server, team_over=team_over)
    assert role_window(method.acfg) == 40000
    talk = method.talks["test"]
    while talk.size() < 0.8 * 40000:
        talk.begin({"role": "user", "content": "x" * 3000}, method)
    assert talk.size() < 0.8 * 131072  # below server 80%, at role window 80%
    talk.fit(method)
    (event,) = events(method, "compact")
    assert event["ok"]
    role, _, opts = method.llm.requests[-1]
    assert role == "compact"
    assert opts["num_predict"] == 16384 and opts["think"] == "low"
    with pytest.raises(ValueError, match="num_ctx >= 65536"):
        make(
            monkeypatch,
            options={"num_ctx": 32768, "num_predict": 8192},
            team_over={"window": 65536},
        )
    with pytest.raises(ValueError, match="num_ctx >= 44000"):
        make(
            monkeypatch,
            options={"num_ctx": 40000, "num_predict": 12000},
            team_over={"window": 40000},
        )


def test_ollama_chat_sends_top_level_think_and_excludes_it_from_options(tmp_path):
    import http.server
    import threading

    from ai_semi.agents.llm import OllamaLLM

    posted: list[dict] = []

    class Server(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            posted.append(json.loads(raw))
            body = json.dumps({"message": {"content": "ok"}, "eval_count": 4})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cfg = load("agents")["llm"] | {
        "base_url": f"http://127.0.0.1:{server.server_port}",
        "cache_dir": str(tmp_path),
    }
    llm = OllamaLLM(cfg)
    msgs = [{"role": "user", "content": "summarize"}]
    r1 = llm.chat(msgs, [], {"num_predict": 1024, "think": "low"})
    r2 = llm.chat(msgs, [], {"num_predict": 1024})
    server.shutdown()
    assert len(posted) == 2 and r1.cache_key != r2.cache_key
    assert posted[0]["think"] == "low" and "think" not in posted[0]["options"]
    assert posted[0]["options"]["num_predict"] == 1024
    assert "think" not in posted[1] and "think" not in posted[1]["options"]


def test_compact_retry_recovers_on_second_attempt_and_charges_both_calls(
    monkeypatch, tmp_path
):
    team_over = {"window": 40000, "compact_predict": 16384, "compact_think": "low"}
    server = {"num_ctx": 131072, "num_predict": 8192, "seed": 8803}
    method = make(monkeypatch, tmp_path / "ok", options=server, team_over=team_over)
    method.llm.summary = [
        Reply("partial", [], 500, 16384),  # cut off at compact_predict cap
        "Clean summary on retry.",
    ]
    talk = method.talks["test"]
    while talk.size() < 0.8 * 40000:
        talk.begin({"role": "user", "content": "x" * 3000}, method)
    seconds = talk.fit(method)
    assert events(method, "error") == []
    (event,) = events(method, "compact")
    assert event["ok"] and event["fallback"] == ""
    assert talk.summary["content"].endswith("Clean summary on retry.")
    compact_reqs = [(m, o) for r, m, o in method.llm.requests if r == "compact"]
    assert len(compact_reqs) == 2
    assert "seed" not in compact_reqs[0][1]
    assert compact_reqs[1][1]["seed"] == 8804
    assert "summary cut off at 16384 tokens" in compact_reqs[1][0][1]["content"]
    calls = [c for c in events(method, "llm_call") if c["role"] == "compact"]
    assert len(calls) == 2
    assert seconds == pytest.approx(calls[0]["think_s"] + calls[1]["think_s"])
    assert seconds > calls[1]["think_s"]

    # Both attempts fail -> 1 error event, trim fallback, both calls charged
    method2 = make(monkeypatch, tmp_path / "fail", options=server, team_over=team_over)
    method2.llm.summary = [Reply("partial", [], 500, 16384), ""]
    talk2 = method2.talks["test"]
    while talk2.size() < 0.8 * 40000:
        talk2.begin({"role": "user", "content": "x" * 3000}, method2)
    seconds2 = talk2.fit(method2)
    (err,) = events(method2, "error")
    assert err["tool"] == "compact" and "empty summary" in err["error"]
    (ev2,) = events(method2, "compact")
    assert not ev2["ok"] and ev2["fallback"] == "trim"
    calls2 = [c for c in events(method2, "llm_call") if c["role"] == "compact"]
    assert len(calls2) == 2
    assert seconds2 == pytest.approx(calls2[0]["think_s"] + calls2[1]["think_s"])


def test_live_check_replays_saved_compactions(monkeypatch, tmp_path):
    import importlib.util

    from ai_semi.config import ROOT

    spec = importlib.util.spec_from_file_location(
        "ctx_live_check", ROOT / "scripts" / "ctx_live_check.py"
    )
    live_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live_check)

    team_over = {"window": 65536, "compact_predict": 16384, "compact_think": "low"}
    server = {"num_ctx": 131072, "num_predict": 8192}
    method = make(monkeypatch, tmp_path / "live", options=server, team_over=team_over)
    run = tmp_path / "runs" / "r1"
    (run / "agents").mkdir(parents=True)
    saved_in = [
        {"role": "system", "content": "compact rules"},
        {
            "role": "user",
            "content": "Role: test. Limit: at most 3276 words.\n\nhistory",
        },
    ]
    lines_out = [
        {
            "t_h": 289.8,
            "role": role,
            "n": 10,
            "compact": {
                "ok": False,
                "fallback": "trim",
                "tokens_before": 53207,
                "tokens_after": 7143,
                "in": saved_in,
                "out": {},
            },
        }
        for role in ("test", "search")
    ]
    with (run / "agents" / "transcript.jsonl").open("w") as handle:
        handle.write("".join(json.dumps(x) + "\n" for x in lines_out))
    out = live_check.check_compaction(method, [run], tmp_path / "cache")
    assert out["ok"] and len(out["replayed"]) == 2
    assert [item["role"] for item in out["replayed"]] == ["test", "search"]
    sent = [r[1] for r in method.llm.requests if r[0] == "compact"]
    ask = "history\n\nKeep your summary under 47185 characters."  # today's
    assert len(sent) == 2 and all(s[1]["content"].endswith(ask) for s in sent)
    assert all(s[0]["content"] == fixed_text("compact", []) for s in sent)  # today's


def test_gemini_carried_compaction_resets_stream_and_routes_role_llm(tmp_path):

    from test_agents import _FakeStreamProc

    from ai_semi.agents.gemini import GeminiLLM

    spawned: list[tuple[list[str], _FakeStreamProc]] = []
    compact_cmds: list[list[str]] = []

    def fake_popen(cmd, **kwargs):
        if "gemini-3.8-flash-high" in cmd:  # the compact call: one turn of its own
            compact_cmds.append(cmd)
            summary = "C3 x_mean shifted up at 20 h; claim 1 open."
            usage = {"input_tokens": 12000, "output_tokens": 30}
            result = {"status": "SUCCESS", "response": summary, "usage": usage}
            return _FakeStreamProc([[{"event": "result", "result": result}]])
        reply_ev = {
            "event": "result",
            "result": {
                "status": "SUCCESS",
                "response": '{"text": "checked C3", "tool_calls": []}',
                "usage": {
                    "input_tokens": 8900,
                    "output_tokens": 25,
                    "cache_read_tokens": 0,
                },
            },
        }
        proc = _FakeStreamProc([[reply_ev] for _ in range(10)])
        spawned.append((cmd, proc))
        return proc

    over = {
        "team": {
            "llm": "gemini",
            "features": CARRIED,
            "window": 40000,
        },
        # Keep [llm].options.num_ctx = 16384 to prove carried() uses [gemini].options!
        "llm": {"options": {"num_ctx": 16384, "num_predict": 8192}},
        "gemini": {
            "cache": False,
            "cache_dir": str(tmp_path),
            "usage_fn": lambda: {
                "used_5h": 0.1,
                "used_weekly": 0.1,
                "reset_5h": "",
                "reset_weekly": "",
            },
            "sleep_fn": lambda s: None,
            "popen_fn": fake_popen,
        },
        "role_llm": {
            "critic": "stub",
            "compact": {
                "llm": "gemini",
                "model": "gemini-3.8-flash-high",
                "popen_fn": fake_popen,
                "usage_fn": lambda: {
                    "used_5h": 0.1,
                    "used_weekly": 0.1,
                    "reset_5h": "",
                    "reset_weekly": "",
                },
            },
        },
    }
    cfg = load("methods") | {"agents": load("agents", over)}
    method = AgentTeam(cfg)
    method.bind(RunContext("agents", tmp_path, EventLog()))

    assert (
        isinstance(method.llm, GeminiLLM) and method.llm.model == "gemini-4-neon-medium"
    )
    assert method.llms["critic"].name == "stub"
    assert isinstance(method.llms["compact"], GeminiLLM)
    assert method.llms["compact"].model == "gemini-3.8-flash-high"
    assert method.llms["compact"].quota is method.llm.quota  # shared quota guard!

    # Run 2 wakes on 'test' role -> reuses same _AgyStream across wakes!
    test_agent = next(a for a in method.agents if a.role == "test")
    method.now_h = 24.0
    test_agent.run(method, {"now_h": 24.0, "why": "sweep"}, [])
    method.now_h = 48.0
    test_agent.run(method, {"now_h": 48.0, "why": "sweep"}, [])
    assert len(spawned) == 1 and not spawned[0][1].terminated

    # Fill 'test' to 80% of 40,000 -> compaction runs on gemini-3.8-flash-high
    talk = method.talks["test"]
    while talk.size() < 0.8 * 40000:
        talk.begin({"role": "user", "content": "x" * 3000}, method)
    method.now_h = 72.0
    test_agent.run(method, {"now_h": 72.0, "why": "sweep"}, [])

    assert len(compact_cmds) == 1 and "gemini-3.8-flash-high" in compact_cmds[0]
    assert len(spawned) == 2  # pre-compaction stream closed and reset cleanly!
    assert spawned[0][1].terminated and not spawned[1][1].terminated
    method.close()
    assert spawned[1][1].terminated


def test_compact_reply_past_the_cap_is_over_the_limit_where_no_cap_applies(
    monkeypatch, tmp_path
):
    # Block 1 on agy: 20 of 24 compactions logged "summary cut off at 16384 tokens",
    # but agy applies no output cap; those replies were whole, and too long
    from ai_semi.agents.gemini import GeminiLLM

    assert not GeminiLLM({}).caps_output and GeminiLLM({"backend": "rest"}).caps_output
    team_over = {"window": 40000, "compact_predict": 16384}
    server = {"num_ctx": 131072, "num_predict": 8192, "seed": 8803}
    method = make(monkeypatch, tmp_path, options=server, team_over=team_over)
    method.llm.caps_output = False  # as GeminiLLM on agy
    whole = Reply("x" * 80_000, [], 500, 20_205)  # about 20,000 tokens, not cut
    method.llm.summary = [whole, whole]
    talk = method.talks["test"]
    while talk.size() < 0.8 * 40000:
        talk.begin({"role": "user", "content": "x" * 3000}, method)
    talk.fit(method)
    (err,) = events(method, "error")
    assert "over 8000" in err["error"] and "cut off" not in err["error"]  # 20%


def test_agy_compact_is_asked_for_the_limit_and_a_cut_reply_goes_straight_to_trim(
    monkeypatch, tmp_path
):
    # agy takes no output cap, so its reader stops the summary past
    # the limit (a cut summary loses its end, the newest events; trim keeps
    # those). A cut isn't retried: in the live check both retries were cut again
    team_over = {"window": 40000, "compact_predict": 16384}
    server = {"num_ctx": 131072, "num_predict": 8192, "seed": 8803}
    method = make(monkeypatch, tmp_path, options=server, team_over=team_over)
    method.llm.caps_output = False  # as GeminiLLM on agy
    cut = Reply("x" * 32_004, [], 500, 8001, cut=True)
    method.llm.summary = [cut, cut]
    talk = method.talks["test"]
    while talk.size() < 0.8 * 40000:
        talk.begin({"role": "user", "content": "x" * 3000}, method)
    talk.fit(method)
    asked = [o["num_predict"] for r, _, o in method.llm.requests if r == "compact"]
    assert asked == [8000]  # the limit (20% of 40,000), not compact_predict; no retry
    (err,) = events(method, "error")
    assert "cut at the 8000-token cap" in err["error"]
    (done,) = events(method, "compact")
    assert done["cut_at_cap"] and not done["ok"] and done["fallback"] == "trim"


def test_block_2b_has_room_to_compact_to_20_percent_of_its_window():
    import tomllib

    from ai_semi.agents.conversation import (
        MARGIN,
        THINK_ROOM,
        provider_options,
    )
    from ai_semi.config import ROOT

    job = tomllib.loads((ROOT / "configs/jobs/ctx_gemini_036_2b.toml").read_text())
    acfg = load("agents", job["agents"])
    team, window = acfg["team"], role_window(acfg)
    server_ctx = provider_options(acfg, "compact")["num_ctx"]
    room = server_ctx - team["compact_at"] * window - MARGIN - 4000  # role text
    assert team["compact_to"] == 0.2 and room >= 0.2 * window + THINK_ROOM


def test_compact_ask_and_retry_note_end_with_the_character_limit_in_plain_words(
    monkeypatch, tmp_path
):
    # The compact ask states, in characters, the limit failure() counts, as the
    # message's last words, after the conversation.
    # The server has room for the retry whatever the role text's length.
    server, team_over = {"num_ctx": 48000, "num_predict": 400}, TEN | {"window": 40000}
    method = make(monkeypatch, tmp_path, options=server, team_over=team_over)
    method.llm.summary = "y" * 20000  # 5,000 tokens against 4,000: both attempts fail
    talk = method.talks["test"]
    fill(talk, method, below=False)
    earlier = render(talk.messages[1 : talk.starts[-1]])
    talk.fit(method)
    chars, asked = 4000 * CHARS_PER_TOKEN, 14400  # asks 90%: 2c's search was 3% over
    first, retry = [
        r[1][1]["content"] for r in method.llm.requests if r[0] == "compact"
    ]
    keep = f"Keep your summary under {asked} characters."
    assert first == f"Role: test.\n\n{earlier}\n\n{keep}"
    assert retry == f"{first}\n\nPrevious summary failed (summary of about 5000 " + (
        f"tokens, over 4000). Write only the plain-text summary. {keep}"
    )
    rules = fixed_text("compact", [])
    assert "character limit" in rules and "end of the message" in rules
    assert "length limit" not in rules and "within the limit" not in rules
    assert failure(Reply("y" * chars, [], 0, 10), 10**6, 4000) == ""
    assert failure(Reply("y" * (chars + CHARS_PER_TOKEN), [], 0, 10), 10**6, 4000)
