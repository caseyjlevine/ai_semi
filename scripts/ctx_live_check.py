"""Live check of carried context on the real model server, before the 1-day
job. A few minutes on the Colab GPU; exits 1 if any check fails.

    eval "$(scripts/colab_llm.sh env)"
    PYTHONPATH=src python scripts/ctx_live_check.py configs/jobs/ctx_a.toml \\
        faa671052958 a42828216a4e

1. Load: the model at the job's ``num_ctx`` is wholly on the GPU (``/api/ps``); its
   memory and measured token rates.
2. Compaction: the test role's conversation, rebuilt from a recorded run's events and
   LLM cache (the real briefs weren't saved: each wake's brief is rebuilt from its
   ``wake`` event) up to 80% of the window as the server counts it, goes through the
   compact path. The summary must come back within 10% and not cut off.
3. Thinking: one tool-chain turn of a role through ``Agent.run``, with its thinking
   passed back; the server must accept it, count it (the same request without the
   thinking is shorter) and reply.

The recorded runs are found in the results, then the earlier results folders
(``local.toml``), with the LLM cache beside them, or given as folders. ``--saved N``
(Gemini through agy) replays only the runs' last N saved compactions:
agy has no ``/api/ps`` and no thinking to pass back. Writes report.json, events.jsonl
and transcript.jsonl to ``results/live_check/<stamp>_<code>/``. Calls are live: the
LLM cache is off.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import tomllib
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from ai_semi.agents.agent import fixed_text, schema
from ai_semi.agents.conversation import Conversation, keep_under, role_window
from ai_semi.agents.llm import server_url
from ai_semi.agents.team import AgentTeam
from ai_semi.config import RESULTS_DIR, code_version, find
from ai_semi.context import EventLog, RunContext
from ai_semi.job import Job

GIB = 2**30
TRIP = {"entity_id": "T1-chamber-A", "view": "depth", "column": "depth_resid", "z": 4.8}
BRIEF = {"now_h": 300.0, "why": "trip", "trips": [TRIP], "claims": [], "verdicts": []}


def post(cfg: dict, path: str, body: dict | None = None) -> dict:
    """One request to the model server (the Colab proxy when LLM_REMOTE_URL is set)."""
    headers = {"Content-Type": "application/json"}
    if os.environ.get("LLM_REMOTE_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['LLM_REMOTE_TOKEN']}"
    data = json.dumps(body).encode() if body is not None else None
    url = server_url(cfg).rstrip("/") + path
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=cfg["timeout_s"]) as answer:
        return json.loads(answer.read())


def rates(data: dict) -> dict:
    """Measured prompt and generation rates of one reply, tokens/s."""
    out = {"prompt_tokens": data.get("prompt_eval_count", 0)}
    for name, count, ns in (
        ("prompt_tok_s", "prompt_eval_count", "prompt_eval_duration"),
        ("gen_tok_s", "eval_count", "eval_duration"),
    ):
        if data.get(ns):
            out[name] = round(data[count] / (data[ns] / 1e9), 1)
    return out


def chat(cfg: dict, messages: list, tools: list, num_predict: int) -> dict:
    options = cfg["options"] | {"num_predict": num_predict}
    body = {"model": cfg["model"], "messages": messages, "tools": tools}
    body |= {"stream": False, "options": options, "keep_alive": cfg["keep_alive"]}
    return post(cfg, "/api/chat", body)


def check_load(cfg: dict) -> dict:
    """Load the model at the window size; report where it sits and its rates."""
    data = chat(cfg, [{"role": "user", "content": "Say ok."}], [], 64)
    loaded = [m for m in post(cfg, "/api/ps")["models"] if m["name"] == cfg["model"]]
    if not loaded:
        return {"ok": False, "why": f"{cfg['model']} not in /api/ps"}
    model = loaded[0]
    size, vram = model.get("size", 0), model.get("size_vram", 0)
    out = {"ok": size > 0 and vram >= size, "size_gib": round(size / GIB, 2)}
    out |= {
        "vram_gib": round(vram / GIB, 2),
        "context_length": model.get("context_length"),
    }
    return out | {"short_call": rates(data)}


def wakes(run: Path, cache: Path, role: str):
    """A recorded run's wakes for ``role``: a rebuilt brief, then the messages."""
    with (run / "events.jsonl").open() as handle:
        events = [e for e in map(json.loads, handle) if e["arm"] == "agents"]
    buffer = []
    for e in events:
        if e["kind"] != "wake":
            buffer.append(e)
            continue
        brief = {"now_h": round(e["t_h"], 2)} | e["data"]
        brief["note"] = "rebuilt from the run's log; the real brief was not saved"
        said = []
        for b in buffer:
            data = b["data"]
            if b["kind"] == "llm_call" and data.get("role") == role:
                path = cache / f"{data['cache_key']}.json"
                msg = json.loads(path.read_text())["message"] if path.exists() else {}
                calls = [{"function": c["function"]} for c in msg.get("tool_calls", [])]
                reply = {"role": "assistant", "content": msg.get("content", "")}
                said.append(reply | ({"tool_calls": calls} if calls else {}))
            elif b["kind"] == "tool_call" and data.get("role") == role:
                out = data["out"][:1500]
                said.append({"role": "tool", "content": out, "tool_name": data["tool"]})
        yield {"role": "user", "content": json.dumps(brief, default=str)}, said
        buffer = []


def saved_compactions(runs: list[Path]) -> list[dict]:
    """Saved ``compact`` records from ``agents/transcript.jsonl`` in ``runs``."""
    found = []
    for run in runs:
        path = run / "agents" / "transcript.jsonl"
        if path.exists():
            with path.open() as handle:
                found += [
                    {"run": run.name} | line
                    for line in map(json.loads, handle)
                    if "compact" in line
                ]
    return found


def todays_ask(request: list[dict], limit: int) -> list[dict]:
    """A saved compact request on today's text: today's compact role text, its retry
    note, if it was a retry, left out, and today's size asked for (``keep_under``) in
    place of its own (added when it asked none at the end, as older requests did)."""
    request = copy.deepcopy(request)
    request[0]["content"] = fixed_text("compact", [])
    text = request[1]["content"].split("\n\nPrevious summary failed (")[0]
    head, _, last = text.rpartition("\n\n")
    if not last.startswith("Keep your summary under "):
        head = text
    request[1]["content"] = f"{head}\n\n{keep_under(limit)}"
    return request


def check_saved_compactions(team: AgentTeam, saved: list[dict]) -> dict:
    """Replay saved ``compact`` inputs through the current compact settings."""
    window = role_window(team.acfg)
    limit = int(team.acfg["team"]["compact_to"] * window)
    items = []
    for rec in saved:
        role, comp = rec["role"], rec["compact"]
        talk = Conversation(role, "", carried=True)
        team.now_h = rec["t_h"]
        calls_before = len(team.ctx.events.events)
        start = time.monotonic()
        req, reply, error, seconds, cut = talk._compact(
            team, todays_ask(comp["in"], limit), comp["tokens_before"], limit
        )
        wall = time.monotonic() - start
        text = reply.text.strip() if reply else ""
        est = len(reply.text) // 4 if reply else 0
        ok = not error and reply is not None and bool(text) and est <= limit
        record = {
            "ok": ok,
            "fallback": "trim" if not ok else "",
            "tokens_before": comp["tokens_before"],
            "tokens_after": est,
            "cut_at_cap": cut,
        }
        team.log("compact", role=role, **record)
        out = {"content": reply.text, "thinking": reply.thinking} if reply else {}
        talk.write(team, {"compact": record | {"in": req, "out": out}})
        recent = team.ctx.events.events[calls_before:]
        llm_calls = [
            e["data"]
            for e in recent
            if e["kind"] == "llm_call" and e["data"]["role"] == "compact"
        ]
        items.append(
            {
                "run": rec.get("run", ""),
                "role": role,
                "t_h": round(rec["t_h"], 2),
                "ok": ok,
                "error": error,
                "attempts": len(llm_calls),
                "tokens_before": comp["tokens_before"],
                "summary_chars": len(text),
                "summary_est_tokens": est,
                "limit_tokens": limit,
                "llm_calls": llm_calls,
                "wall_s": round(wall, 1),
                "charged_s": round(seconds),
                "summary_head": text.splitlines()[:10],
            }
        )
    return {"ok": bool(items) and all(i["ok"] for i in items), "replayed": items}


def check_compaction(team: AgentTeam, runs: list[Path], cache: Path) -> dict:
    """Replay saved ``compact`` inputs when present; else fill test role to 80%."""
    if saved := saved_compactions(runs):
        return check_saved_compactions(team, saved)
    cfg, talk = team.acfg["llm"], team.talks["test"]
    agent = next(a for a in team.agents if a.role == "test")
    tools = [schema(t) for t in agent.tools]
    window = role_window(team.acfg)
    target, anchor, n_wakes = team.acfg["team"]["compact_at"] * window, {}, 0
    for _ in range(4):  # the recorded runs, again if they are too short
        for run in runs:
            for brief, said in wakes(run, cache, "test"):
                team.now_h = json.loads(brief["content"])["now_h"]
                talk.begin(brief, team)
                for message in said:
                    talk.add(message, team)
                n_wakes += 1
                if talk.size() < target:
                    continue
                anchor = chat(cfg, talk.messages, tools, 1)  # the server's own count
                talk.counted, talk.counted_len = (
                    anchor["prompt_eval_count"],
                    len(talk.messages),
                )
                if talk.size() >= target:
                    return compact(team, talk, n_wakes, rates(anchor))
    return {"ok": False, "why": f"never reached 80%: {talk.size()} tokens"}


def compact(team: AgentTeam, talk, n_wakes: int, anchor: dict) -> dict:
    window = role_window(team.acfg)
    start = time.monotonic()
    seconds = talk.fit(team)
    wall = time.monotonic() - start
    events = team.ctx.events.events
    done = [e["data"] for e in events if e["kind"] == "compact"]
    done = done[-1] if done else {}
    call = [e["data"] for e in events if e["kind"] == "llm_call"]
    call = call[-1] if call and call[-1]["role"] == "compact" else {}
    errors = [e["data"]["error"] for e in events if e["kind"] == "error"]
    summary = talk.summary["content"] if talk.summary else ""
    out = {
        "ok": bool(done.get("ok")) and done.get("tokens_after", window) < 0.8 * window
    }
    out |= {"wakes": n_wakes, "anchor_call": anchor, "compact_event": done}
    out |= {"compact_call": call, "wall_s": round(wall, 1), "charged_s": round(seconds)}
    out |= {"summary_chars": len(summary), "summary_est_tokens": len(summary) // 4}
    out |= {"limit_tokens": int(team.acfg["team"]["compact_to"] * window)}
    return out | {"errors": errors, "summary_head": summary.splitlines()[:15]}


def check_thinking(team: AgentTeam) -> dict:
    """One tool-chain turn through Agent.run with thinking passed back."""
    cfg, seen = team.acfg["llm"], []
    real = team.llm.chat

    def record(messages, tools, options=None):
        reply = real(messages, tools, options)
        seen.append((copy.deepcopy(messages), tools, reply))
        return reply

    team.llm.chat = record
    for role in ("search", "test"):
        agent = next(a for a in team.agents if a.role == role)
        team.now_h = BRIEF["now_h"]
        agent.run(team, BRIEF, [])
        chain = [
            (messages, tools, reply)
            for messages, tools, reply in seen
            if messages[-1]["role"] == "tool"
            and any(m.get("thinking") for m in messages if m["role"] == "assistant")
        ]
        if chain:
            break
    team.llm.chat = real
    if not chain:
        return {
            "ok": False,
            "why": "no tool call carried thinking; nothing passed back",
        }
    messages, tools, reply = chain[0]
    bare = [{k: v for k, v in m.items() if k != "thinking"} for m in messages]
    without = chat(cfg, bare, tools, 1)["prompt_eval_count"]
    counted = reply.context_tokens - without
    sane = bool(reply.text.strip() or reply.tool_calls)
    out = {"ok": counted > 0 and sane, "role": role, "calls": len(seen)}
    out |= {"prompt_with_thinking": reply.context_tokens, "prompt_without": without}
    out |= {"reply_text": reply.text[:400], "reply_tool_calls": reply.tool_calls}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Live check of carried context.")
    parser.add_argument("job", type=Path, help="the job file (window, model)")
    parser.add_argument(
        "runs", nargs="+", help="recorded runs to rebuild the test role"
    )
    out = RESULTS_DIR / "live_check"
    parser.add_argument("--out", type=Path, default=out, help="where the report goes")
    parser.add_argument("--saved", type=int, default=0, help="last N compactions only")
    args = parser.parse_args()
    job = Job(tomllib.loads(args.job.read_text()))
    acfg = copy.deepcopy(job.cfg["agents"])
    acfg["team"]["features"] = [f for f in acfg["team"]["features"] if f != "llm_cache"]
    code = code_version()
    folder = args.out / f"{datetime.now():%Y%m%d-%H%M%S}_{code}"
    folder.mkdir(parents=True)
    events = EventLog(folder)
    team = AgentTeam(job.cfg["methods"] | {"agents": acfg})
    team.bind(RunContext("agents", folder, events))
    report = {"code_version": code, "job": str(args.job), "runs": args.runs}
    report |= {
        "model": acfg["llm"]["model"],
        "role_window": role_window(acfg),
        "options": acfg["llm"]["options"],
    }
    report |= {"server": server_url(acfg["llm"]), "machine": os.uname().nodename}
    report["started_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    runs = [Path(r) if Path(r).is_dir() else find(f"runs/{r}") for r in args.runs]
    cache = Path("llm_cache")  # under every results root, newest first
    checks = {
        "load": lambda: check_load(acfg["llm"]),
        "compaction": lambda: check_compaction(team, runs, cache),
        "thinking": lambda: check_thinking(team),
    }
    if args.saved:
        last = saved_compactions(runs)[-args.saved :]
        checks = {"compaction": lambda: check_saved_compactions(team, last)}
    for name, check in checks.items():
        print(f"{name} ...", flush=True)
        try:
            report[name] = check()
        except Exception as error:  # a failed check is reported, the others still run
            report[name] = {"ok": False, "why": f"{type(error).__name__}: {error}"}
        print(json.dumps(report[name], indent=1, default=str)[:3000], flush=True)
    events.close()
    report["ok"] = all(report[k]["ok"] for k in checks)
    with (folder / "report.json").open("x") as handle:
        json.dump(report, handle, indent=1, default=str)
    latest = folder.parent / "LATEST.txt.tmp"
    latest.write_text(folder.name + "\n")
    os.replace(latest, folder.parent / "LATEST.txt")
    print(f"{'PASS' if report['ok'] else 'FAIL'}: {folder / 'report.json'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
