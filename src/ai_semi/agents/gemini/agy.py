"""Antigravity CLI (``agy``) prompt formatting and reply parsing; the REST call."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

from ai_semi.agents.llm import CHARS_PER_TOKEN, json_call
from ai_semi.types import InfrastructureError

DENY_TOOLS = '{"permissions":{"deny":["*"]},"toolPermission":"strict"}'
MAX_BURST_RETRIES = 12
QUOTA_MARKERS = (
    "429",
    "quota",
    "rate limit",
    "rate_limit",
    "resource_exhausted",
    "resource exhausted",
    "capacity",
    "overloaded",
    "too many requests",
)
HARNESS_HEADER = (
    "=== FAB AGENT TEXT-JSON PROTOCOL ===\n"
    "1. Native function calling is DISABLED in this CLI session: NEVER emit any native "
    "function_call/tool_call block and NEVER call Antigravity/IDE built-in tools "
    "(read_file, view_file, list_dir, grep_search, run_command, finish, etc.).\n"
    "2. Output PLAIN TEXT containing ONLY one raw JSON object (no markdown fences, "
    "no prose before or after):\n"
    '{"text": "<concise summary>", '
    '"tool_calls": [{"name": "<action_name>", "arguments": {<args>}}]}\n'
    '3. Choose action names from [Fab Agent Tools] below, or set "tool_calls": [] '
    "when ready to finish your turn.\n"
    "4. For entity_type arguments, use 'etch_chamber', 'dep_tool', 'scanner', or "
    "'metrology_tool' (never column names like 'chamber_id' or 'chamber')."
)
JSON_REMINDER = (
    "Output PLAIN TEXT only (NO native function_call block) with raw JSON "
    '{"text": "<summary>", "tool_calls": [{"name": "<name>", "arguments": {...}}]} '
    '("tool_calls": [] when done; never call Antigravity built-in tools).'
)


def strip_thinking(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop per-turn ``thinking`` keys so carried prefixes match across wakes."""
    return [{k: v for k, v in m.items() if k != "thinking"} for m in messages]


def estimate_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
    """Character-based token floor for ``messages`` plus ``tools``."""
    chars = sum(len(json.dumps(m, default=str)) for m in messages)
    return (chars + len(json.dumps(tools))) // CHARS_PER_TOKEN


def format_prompt(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]], json_mode: bool = True
) -> str:
    """Render ``messages`` and ``tools`` for Turn 1 of a stream or a 1-turn call."""
    parts = [HARNESS_HEADER] if json_mode else []
    if json_mode and tools:
        lines = []
        for item in tools:
            fn = item.get("function") or {}
            props = fn.get("parameters", {}).get("properties", {})
            sig = ", ".join(f"{k}: {v.get('type', 'any')}" for k, v in props.items())
            lines.append(f"- {fn.get('name')}({sig}): {fn.get('description', '')}")
        parts.append("[Fab Agent Tools]\n" + "\n".join(lines))
    for msg in messages:
        role = msg.get("role", "user")
        head = (
            f"[Tool result: {msg.get('tool_name', 'tool')}]"
            if role == "tool"
            else f"[{role.upper()}]"
        )
        calls = [
            json.dumps(c["function"], default=str) for c in msg.get("tool_calls") or []
        ]
        body = "\n".join(
            [str(msg.get("content", "")), *(f"calls {c}" for c in calls)]
        ).strip()
        parts.append(f"{head}\n{body}")
    return "\n\n".join([*parts, *([JSON_REMINDER] if json_mode else [])])


def format_delta(delta: list[dict[str, Any]]) -> str:
    """Render new messages since the previous turn (skipping echoed assistant)."""
    rest = delta[1:] if delta and delta[0].get("role") == "assistant" else delta
    parts = [
        f"[Tool result: {m.get('tool_name', 'tool')}]\n{m.get('content', '')}"
        if m.get("role") == "tool"
        else f"[{m.get('role', 'user').upper()}]\n{m.get('content', '')}"
        for m in rest
    ]
    return "\n\n".join([*parts, JSON_REMINDER])


def parse_agent_reply(
    raw: str, allowed_tools: set[str]
) -> tuple[str, list[dict[str, Any]]]:
    """Parse ``{"text", "tool_calls"}`` from model text (including fenced JSON)."""
    cleaned = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.S)
    decoder, obj = json.JSONDecoder(), None
    for cand in (cleaned, *([fenced.group(1)] if fenced else [])):
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                obj = parsed
                break
        except json.JSONDecodeError:
            pass
    for idx in range(len(cleaned)) if obj is None else ():
        if cleaned[idx] == "{":
            try:
                parsed, _ = decoder.raw_decode(cleaned, idx)
                if isinstance(parsed, dict) and (
                    {"text", "tool_calls", "tool", "name"} & set(parsed)
                ):
                    obj = parsed
                    break
            except json.JSONDecodeError:
                continue
    if obj is None:
        return cleaned, json_call(cleaned, allowed_tools)
    raw_calls = obj.get("tool_calls")
    if raw_calls is None and (obj.get("tool") or obj.get("name")):
        raw_calls = [obj]
    calls: list[dict[str, Any]] = []
    for item in raw_calls if isinstance(raw_calls, list) else []:
        if not isinstance(item, dict):
            continue
        fn = item["function"] if isinstance(item.get("function"), dict) else item
        name = str(fn.get("name") or fn.get("tool") or "")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if name in allowed_tools and isinstance(args, dict):
            calls.append({"name": name, "arguments": args})
    return str(obj.get("text") or obj.get("content") or obj.get("summary") or ""), calls


def rest_generate(
    cfg: dict[str, Any],
    model: str,
    messages: list[dict],
    tools: list[dict],
    opts: dict,
    json_mode: bool,
) -> dict[str, Any]:
    """Optional stdlib REST fallback when ``backend = 'rest'``."""
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise InfrastructureError("GEMINI_API_KEY missing for backend='rest'")
    base = cfg.get(
        "api_base", "https://generativelanguage.googleapis.com/v1beta"
    ).rstrip("/")
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": format_prompt(messages, tools, json_mode)}],
            }
        ],
        "generationConfig": {
            "temperature": opts.get("temperature", 0.0),
            "maxOutputTokens": opts.get("num_predict", 8192),
        },
    }
    req = urllib.request.Request(
        f"{base}/models/{model}:generateContent",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
    )
    with urllib.request.urlopen(req, timeout=cfg["timeout_s"]) as resp:
        doc = json.loads(resp.read())
    parts = doc.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    raw_text = "".join(str(p.get("text", "")) for p in parts)
    allowed = {t["function"]["name"] for t in tools if "function" in t}
    text, calls = (
        parse_agent_reply(raw_text, allowed) if json_mode else (raw_text.strip(), [])
    )
    meta = doc.get("usageMetadata") or {}
    return {
        "message": {
            "content": text,
            "tool_calls": [{"function": c} for c in calls],
            "thinking": "",
        },
        "prompt_eval_count": int(
            meta.get("promptTokenCount", estimate_tokens(messages, tools))
        ),
        "eval_count": max(1, int(meta.get("candidatesTokenCount", 1))),
        "done_reason": "stop",
    }
