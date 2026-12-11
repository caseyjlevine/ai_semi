"""The agents' transcripts as one readable conversation.

    PYTHONPATH=src python scripts/transcript.py <job_id> [...]

Reads only a job's events.jsonl (one arm, default ``agents``), the arm's word-for-word
``transcript.jsonl`` when the run has one, else the LLM cache (each reply's
text and thinking), and the role texts; never ``sealed/``, the score or truth. Jobs
are found in the results, then the earlier results folders (``local.toml``), with the
LLM cache beside them. Writes one page to ``results/transcripts/<stamp>_<code>/``.
"""

from __future__ import annotations

import argparse
import html
import json
import os
from datetime import datetime
from pathlib import Path

SKIP = {
    "step",
    "start",
    "threshold",
    "wm_fit",
    "quota_pause",
    "quota_resume",
}  # bookkeeping, not part of the story
ROLES = ("search", "test", "critic", "solo", "compact", "tool")
WORD_FOR_WORD = {"llm_call", "tool_call", "case_recall", "compact"}  # in the transcript
LIMITS = (
    "The exact prompt is not saved: each wake shows what the log recorded of the "
    "brief. The log cuts tool inputs at 1,000 characters and tool answers at 2,000."
)
WORDS = (
    "Briefs, replies, thinking and tool answers are word for word from the run's "
    "transcript; tool answers as the agent saw them (cut at 1,500 characters)."
)
CSS = """
:root{--bg:#fff;--fg:#1d1d1f;--mute:#6b6b70;--line:#e3e3e8;--search:#e8f0fe;
--test:#e6f4ea;--critic:#fef3e0;--solo:#f1e8fd;--compact:#fde8ef;--tool:#f4f4f6;
--err:#b3261e;
--link:#0b57d0}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#e8e8ea;--mute:#9a9aa0;
--line:#2c2c30;--search:#1c2a40;--test:#1b3024;--critic:#3a2d17;--solo:#2c2140;
--compact:#3d1f2a;--tool:#232327;--err:#f2b8b5;
--link:#8ab4f8}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;
max-width:920px;margin:0 auto;padding:16px}
pre{white-space:pre-wrap;word-break:break-word;margin:4px 0;
font:13px/1.4 ui-monospace,monospace}
.wake{border-top:2px solid var(--line);margin-top:22px;padding-top:6px}
a{color:var(--link)}
.head{font-weight:600}.mute,.note{color:var(--mute);font-size:13px}
.turn,.key{border-radius:10px;padding:8px 12px;margin:8px 0}
.key{display:inline-block;padding:1px 8px;margin-right:6px}
.search{background:var(--search)}.test{background:var(--test)}
.critic{background:var(--critic)}.solo{background:var(--solo)}
.compact{background:var(--compact)}
.tool{background:var(--tool)}.turn.tool{margin-left:32px}.err{color:var(--err)}
"""


def esc(value: object) -> str:
    return html.escape(str(value))


def div(body: str, cls: str = "", extra: str = "") -> str:
    return f'<div class="{cls}"{extra}>{body}</div>'


def pre(text: object) -> str:
    return f"<pre>{esc(text)}</pre>"


def details(label: str, text: object) -> str:
    return f"<details><summary class=mute>{esc(label)}</summary>{pre(text)}</details>"


def clock(t_h: float) -> str:
    """'Day 3 07:15' for simulator hours (day 1 starts at 0 h)."""
    minutes = round(t_h * 60)
    return f"Day {minutes // 1440 + 1} {minutes % 1440 // 60:02d}:{minutes % 60:02d}"


def load_events(run: Path, arm: str) -> list[dict]:
    """The arm's events in log order."""
    with (run / "events.jsonl").open() as handle:
        return [e for e in map(json.loads, handle) if e["arm"] == arm]


def load_said(run: Path, arm: str) -> dict[float, list[dict]]:
    """The arm's word-for-word transcript by wake hour ({} if the run has none)."""
    path, said = run / arm / "transcript.jsonl", {}
    if path.exists():
        with path.open() as handle:
            for line in map(json.loads, handle):
                said.setdefault(round(line["t_h"], 6), []).append(line)
    return said


def reply(cache: Path, key: str) -> dict:
    """The cached reply's message, or {} if it was not saved (``cache`` relative: under
    every results root, newest first)."""
    from ai_semi.agents.llm import read_cache

    return (read_cache(cache, key) or {}).get("message", {})


def note(e: dict) -> str:
    """One line for an event outside the chat turns."""
    data = e["data"]
    if e["kind"] == "leads":
        data = {
            "ranked": "; ".join(
                f"#{r['rank']} {r['entity_id']}" for r in data["ranked"]
            )
        }
    parts = [
        f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
        for k, v in data.items()
        if v is not None and not isinstance(v, dict | list)
    ]
    text = f"{clock(e['t_h'])} · {e['kind']}: {', '.join(parts)}"
    return div(esc(text), "note err" if e["kind"] == "error" else "note")


def args_html(raw: str) -> str:
    """A tool call's arguments, each one as text (code stays code)."""
    try:
        args = json.loads(raw)
    except (TypeError, ValueError):  # cut at 1,000 characters by the log
        return pre(raw)
    if not isinstance(args, dict):
        return pre(raw)
    return "".join(div(esc(k), "mute") + pre(v) for k, v in args.items())


def llm_turn(data: dict, cache: Path) -> str:
    """One agent's reply: its thinking (collapsed), its text, its token counts."""
    msg, role = reply(cache, data.get("cache_key", "")), data.get("role", "")
    body = div(esc(role), "head")
    body += details("thinking", msg["thinking"]) if msg.get("thinking") else ""
    body += pre(msg["content"]) if msg.get("content") else ""
    body += "" if msg else div("reply not saved", "mute")
    tokens = f"{data.get('prompt_tokens')} tokens in, {data.get('reply_tokens')} out"
    body += div(esc(f"{tokens}, {data.get('done_reason')}"), "mute")
    return div(body, f"turn {esc(role)}")


def tool_turn(data: dict) -> str:
    """A tool call (in its agent's colour) and the tool's answer."""
    call = div(f"calls {esc(data.get('tool'))}", "mute") + args_html(
        data.get("args", "")
    )
    head = esc(f"{data.get('tool')} → {data.get('result')}")
    err = " err" if data.get("result") == "error" else ""
    answer = div(head, "head" + err) + pre(data.get("out", ""))
    return div(call, f"turn {esc(data.get('role', ''))}") + div(answer, "turn tool")


def said_turn(line: dict) -> str:
    """One transcript line: a brief or summary, a reply with its thinking and calls, a
    tool's answer, or a compaction (what went in, what came out)."""
    role = line["role"]
    if "compact" in line:
        done = line["compact"]
        head = (
            f"compact ({role}): {done['tokens_before']} → {done['tokens_after']} tokens"
        )
        head += "" if done["ok"] else f", failed: {done['fallback']}"
        body = div(esc(head), "head" + ("" if done["ok"] else " err"))
        body += details("what went in", done["in"][-1]["content"])
        return div(body + pre(done["out"].get("content", "")), "turn compact")
    msg = line["message"]
    if msg["role"] == "system":
        return ""  # the instructions are at the top
    if msg["role"] == "tool":
        err = " err" if msg["content"].startswith(("error", "refused")) else ""
        head = div(esc(f"{msg.get('tool_name')} answers {role}"), "head" + err)
        return div(head + pre(msg["content"]), "turn tool")
    if msg["role"] == "user":
        if msg["content"].startswith("Summary of your earlier work"):
            return div(div(esc(f"summary for {role}"), "head") + pre(msg["content"]),
                       "turn compact")  # fmt: skip
        return div(details(f"brief to {role}", msg["content"]), f"turn {esc(role)}")
    body = div(esc(role), "head")
    body += details("thinking", msg["thinking"]) if msg.get("thinking") else ""
    body += pre(msg["content"]) if msg["content"] else ""
    for call in msg.get("tool_calls", []):
        args = call["function"]["arguments"]
        body += div(f"calls {esc(call['function']['name'])}", "mute")
        body += args_html(args if isinstance(args, str) else json.dumps(args))
    return div(body, f"turn {esc(role)}")


def turns(events: list[dict], cache: Path) -> list[str]:
    """A wake's events in order: replies, tool calls and answers; the rest as notes."""
    out = []
    for e in events:
        if e["kind"] == "llm_call":
            out.append(llm_turn(e["data"], cache))
        elif e["kind"] == "tool_call":
            out.append(tool_turn(e["data"]))
        elif e["kind"] != "case_recall":  # shown in the wake's header
            out.append(note(e))
    return out


def wake_block(
    wake: dict, body: list[dict], alarms: list[dict], cache: Path, said: list[dict]
) -> str:
    """One wake: why, the alarms since the last wake, claims, recalled cases, turns
    (word for word from ``said`` when the run has a transcript)."""
    data = wake["data"]
    trips = ", ".join(dict.fromkeys(map(str, data.get("trips") or [])))
    head = div(esc(f"{clock(wake['t_h'])} · woke on {data.get('why')}")
               + (esc(f" ({trips})") if trips else ""), "head")  # fmt: skip
    worst: dict[str, dict] = {}
    for a in (a["data"] for a in alarms):  # the strongest alarm per machine
        if abs(a.get("z") or 0) >= abs(worst.get(a["entity_id"], {}).get("z") or 0):
            worst[a["entity_id"]] = a
    for entity, a in worst.items():
        head += div(esc(f"alarm: {entity} {a.get('rule')} z {a.get('z')}"), "mute")
    claims = f"open claims {data.get('open_claims')}, accepted {data.get('accepted')}"
    head += div(esc(claims), "mute")
    for e in (e for e in body if e["kind"] == "case_recall"):
        head += "".join(
            div(esc(f"recalled: {line}"), "mute") for line in e["data"]["lines"]
        )
    if said:
        notes = [note(e) for e in body if e["kind"] not in WORD_FOR_WORD]
        return head + "".join([*map(said_turn, said), *notes])
    return head + "".join(turns(body, cache))


def job_facts(run: Path, events: list[dict] = ()) -> str:
    """One line: days, model, code version, the job it continues, and the arm's model
    claims by kind."""
    from ai_semi.explorer import model_claims, model_words

    path = run / "provenance.json"
    prov = json.loads(path.read_text()) if path.exists() else {}
    cfg = prov.get("config", {})
    days = cfg.get("run", {}).get("job", {}).get("days", "?")
    agents = cfg.get("agents", {})
    provider = agents.get("team", {}).get("llm", "")
    if provider == "gemini":
        model = agents.get("gemini", {}).get("model", "gemini")
    elif provider == "stub":
        model = "stub"
    else:
        model = agents.get("llm", {}).get("model", "?")
    text = (
        f"{run.name}: {days} days, model {model}, code {prov.get('code_version', '?')}"
    )
    text += (
        f", continues {prov['continued_from']}" if prov.get("continued_from") else ""
    )
    return f"{text}; {model_words(model_claims(list(events)))}"


def build(
    jobs: list[str], runs: Path, cache: Path, roles: Path, arm: str = "agents"
) -> str:
    """The page for ``jobs``, in the order given (a continuation after its parent)."""
    from ai_semi.config import find  # a chain may span results roots

    folder = {j: runs / j if (runs / j).exists() else find(f"runs/{j}") for j in jobs}
    blocks, days, limits, logged = [], [], LIMITS, {}
    for job in jobs:
        buffer, alarms, said = [], [], load_said(folder[job], arm)
        limits = WORDS if said else limits
        logged[job] = load_events(folder[job], arm)
        for e in logged[job] + [{"kind": "end", "t_h": float("inf")}]:
            if e["kind"] in SKIP:
                continue
            if e["kind"] == "alarm":
                alarms.append(e)
                continue
            if buffer and e["t_h"] != buffer[0]["t_h"]:  # no wake followed: notes
                blocks += turns(buffer, cache)
                buffer = []
            if e["kind"] == "wake":
                day = clock(e["t_h"]).split()[1]
                anchor = "" if day in days else f' id="day{day}"'
                days += [] if day in days else [day]
                these = said.get(round(e["t_h"], 6), [])
                block = wake_block(e, buffer, alarms, cache, these)
                blocks.append(div(block, "wake", anchor))
                buffer, alarms = [], []
            elif e["kind"] != "end":
                buffer.append(e)
    facts = "".join(div(esc(job_facts(folder[j], logged[j])), "mute") for j in jobs)
    instructions = "".join(
        f"<details><summary>{esc(p.stem)} instructions</summary>{pre(p.read_text())}"
        "</details>"
        for p in sorted(roles.glob("*.md"))
    )
    legend = "".join(f'<span class="key {r}">{r}</span>' for r in ROLES)
    index = " ".join(f'<a href="#day{d}">{d}</a>' for d in days)
    return (
        "<!doctype html><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>Agent transcripts</title><style>{CSS}</style>"
        "<h1>Agent transcripts</h1>"
        f"{facts}<p class=mute>{esc(limits)}</p><p>{legend}</p>{instructions}"
        f"<p>Days: {index}</p>{''.join(blocks)}"
    )


def main() -> None:
    from ai_semi.config import RESULTS_DIR, ROOT, code_version, find

    parser = argparse.ArgumentParser(description="Agent transcripts as one page.")
    parser.add_argument(
        "jobs", nargs="+", help="job ids, a continuation after its parent"
    )
    parser.add_argument("--arm", default="agents")
    args = parser.parse_args()
    code = code_version()
    runs = find(f"runs/{args.jobs[0]}").parent  # a continuation sits beside its parent
    page = build(
        args.jobs, runs, Path("llm_cache"), ROOT / "configs" / "roles", args.arm
    )
    folder = RESULTS_DIR / "transcripts" / f"{datetime.now():%Y%m%d-%H%M%S}_{code}"
    folder.mkdir(parents=True)
    out = folder / f"{'_'.join(args.jobs)}.html"
    with out.open("x") as handle:
        handle.write(page)
    with (folder / "provenance.json").open("x") as handle:
        json.dump({"jobs": args.jobs, "arm": args.arm, "code_version": code}, handle)
    latest = folder.parent / "LATEST.txt.tmp"
    latest.write_text(folder.name + "\n")
    os.replace(latest, folder.parent / "LATEST.txt")
    print(out)


if __name__ == "__main__":
    main()
