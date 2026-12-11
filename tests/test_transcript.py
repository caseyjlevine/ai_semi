"""The transcript reader (scripts/transcript.py) on a hand-made wake-up."""

from __future__ import annotations

import importlib.util
import json

from ai_semi.config import ROOT

spec = importlib.util.spec_from_file_location(
    "transcript", ROOT / "scripts" / "transcript.py"
)
transcript = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transcript)


def _event(t_h: float, source: str, kind: str, **data) -> dict:
    return {"t_h": t_h, "arm": "agents", "source": source, "kind": kind, "data": data}


def test_build_one_wake_reads_as_a_conversation_and_survives_a_missing_reply(
    tmp_path,
):
    run, cache, roles = tmp_path / "runs" / "j1", tmp_path / "cache", tmp_path / "roles"
    for folder in (run, cache, roles):
        folder.mkdir(parents=True)
    (roles / "search.md").write_text("Look for changes.")
    message = {"content": "Chamber X drifts up.", "thinking": "check depth first"}
    (cache / "k1.json").write_text(json.dumps({"message": message}))
    events = [
        _event(30.0, "agents.watch", "alarm", entity_id="X-chamber-A", rule="ewma",
               z=4.4),
        _event(30.5, "agents", "case_recall", lines=["X-chamber-A depth up: repaired"]),
        _event(30.5, "ollama", "llm_call", role="search", cache_key="k1"),
        _event(30.5, "agents", "tool_call", role="search", tool="compare",
               args='{"column": "depth"}', result="ok", out="z 5.1"),
        _event(30.5, "ollama", "llm_call", role="test", cache_key="gone"),
        _event(30.5, "agents", "tool_call", role="test", tool="claim",
               args="{not json", result="error", out="ValueError: no view"),
        _event(30.5, "agents", "wake", why="trip", trips=["X-chamber-A", 7],
               open_claims=0, accepted=0),
        _event(54.0, "agents", "check", claim_id=1, decision="open"),
        _event(54.0, "agents", "claim", claim_id=2, role="test", model={
            "kind": "statistic", "class": None, "gpu": False}),
        _event(54.0, "orchestrator", "step", rows={}),
    ]  # fmt: skip
    with (run / "events.jsonl").open("w") as handle:
        handle.write("".join(json.dumps(e) + "\n" for e in events))

    page = transcript.build(["j1"], tmp_path / "runs", cache, roles)

    pieces = [
        "model claims: 0 learned, 1 statistic; fits: 0 on the GPU, 1 on the VM",
        "search instructions",
        'href="#day2"',
        "Day 2 06:30 · woke on trip (X-chamber-A, 7)",
        "alarm: X-chamber-A ewma z 4.4",
        "recalled: X-chamber-A depth up: repaired",
        "check depth first",
        "Chamber X drifts up.",
        "compare → ok",
        "z 5.1",
        "reply not saved",
        "claim → error",
        "ValueError: no view",
        "Day 3 06:00 · check: claim_id 1, decision open",
    ]
    where = [page.find(piece) for piece in pieces]
    assert all(i >= 0 for i in where), [
        p for p, i in zip(pieces, where, strict=True) if i < 0
    ]
    assert where == sorted(where)
    assert "step" not in page.split("Days:")[1]  # bookkeeping is left out


def test_build_reads_the_word_for_word_transcript_when_the_run_has_one(tmp_path):
    run, roles = tmp_path / "runs" / "j1", tmp_path / "roles"
    (run / "agents").mkdir(parents=True)
    roles.mkdir()
    events = [
        _event(30.5, "ollama", "llm_call", role="test", cache_key="not-read"),
        _event(30.5, "agents", "claim", claim_id=1, entity_id="X-chamber-A"),
        _event(30.5, "agents", "wake", why="sweep", trips=[], open_claims=0),
    ]
    with (run / "events.jsonl").open("w") as handle:
        handle.write("".join(json.dumps(e) + "\n" for e in events))
    call = {"function": {"name": "compare", "arguments": {"column": "depth"}}}
    said = [
        {"role": "system", "content": "You are the test agent."},
        {"role": "user", "content": '{"why": "sweep", "claims": []}'},
        {"role": "assistant", "content": "", "tool_calls": [call], "thinking": "hm"},
        {"role": "tool", "content": "error: no view", "tool_name": "compare"},
        {"role": "assistant", "content": "Claimed X-chamber-A."},
    ]
    compact = {"ok": False, "fallback": "trim", "tokens_before": 9, "tokens_after": 3}
    compact |= {"in": [{"content": "rules"}, {"content": "Role: test."}], "out": {}}
    lines = [
        {"t_h": 30.5, "role": "test", "n": n, "message": m} for n, m in enumerate(said)
    ]
    lines.append({"t_h": 30.5, "role": "test", "n": 5, "compact": compact})
    with (run / "agents" / "transcript.jsonl").open("w") as handle:
        handle.write("".join(json.dumps(line) + "\n" for line in lines))

    page = transcript.build(["j1"], tmp_path / "runs", tmp_path / "cache", roles)

    pieces = [
        "word for word from the run",
        "Day 2 06:30 · woke on sweep",
        "brief to test",
        "{&quot;why&quot;: &quot;sweep&quot;, &quot;claims&quot;: []}",
        "hm",
        "calls compare",
        "compare answers test",
        "error: no view",
        "Claimed X-chamber-A.",
        "compact (test): 9 → 3 tokens, failed: trim",
        "Day 2 06:30 · claim: claim_id 1, entity_id X-chamber-A",
    ]
    where = [page.find(piece) for piece in pieces]
    assert all(i >= 0 for i in where), [
        p for p, i in zip(pieces, where, strict=True) if i < 0
    ]
    assert where == sorted(where)
    assert "reply not saved" not in page and "You are the test agent." not in page


def test_links_have_a_readable_colour_in_light_and_dark(tmp_path):
    run = tmp_path / "runs" / "j1"
    run.mkdir(parents=True)
    wake = _event(24.0, "agents", "wake", why="sweep", trips=[], open_claims=0)
    (run / "events.jsonl").write_text(json.dumps(wake) + "\n")
    page = transcript.build(["j1"], tmp_path / "runs", tmp_path, tmp_path)
    css = page.split("<style>")[1].split("</style>")[0]
    light, dark = css.split("@media (prefers-color-scheme:dark)")
    assert "a{color:var(--link)}" in css  # not the browser's blue, unreadable on dark
    assert "--link:" in light and "--link:" in dark
