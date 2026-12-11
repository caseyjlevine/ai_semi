"""Chat models: Ollama's native API (with a response cache) and a no-call stub.

Each reply's tokens become thinking seconds at the model's fixed configured rates, so
results don't depend on where the model runs; each call is logged (``llm_call``).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ai_semi import config
from ai_semi.interfaces import LLM
from ai_semi.types import InfrastructureError, Reply

CHARS_PER_TOKEN = 4  # the stub's token estimate
# Not the model's answer (token, model name, proxy, restart): retried, never cached
NO_ANSWER = (401, 403, 404, 502, 503, 504)


def charge(
    llm: LLM, reply: Reply, rates: dict[str, float], role: str, done: str = ""
) -> Reply:
    """Set the reply's thinking seconds from its tokens and log the call. Prompt tokens
    already charged (``llm.known``, a carried conversation) aren't charged again."""
    reply.context_tokens = reply.prompt_tokens
    reply.prompt_tokens -= min(llm.known, reply.prompt_tokens)
    reply.think_s = (
        reply.prompt_tokens / rates["prompt_tok_s"]
        + reply.gen_tokens / rates["gen_tok_s"]
    )
    llm.log(
        "llm_call",
        role=role,
        model=llm.model,
        prompt_tokens=reply.prompt_tokens,
        context_tokens=reply.context_tokens,
        reply_tokens=reply.gen_tokens,
        think_s=reply.think_s,
        cache_key=reply.cache_key,
        done_reason=done,
    )
    return reply


def server_url(cfg: dict[str, Any]) -> str:
    """The model server: ``LLM_REMOTE_URL`` when set (the Colab proxy; see
    ``scripts/colab_llm.sh env``), else ``[llm] base_url``."""
    return os.environ.get("LLM_REMOTE_URL") or cfg["base_url"]


def provider_url(acfg: dict[str, Any]) -> str:
    """Provenance server URL for ``agents.toml`` (never includes any token/key)."""
    if acfg["team"]["llm"] == "gemini":
        gcfg = acfg.get("gemini", {})
        if gcfg.get("backend", "agy") == "rest":
            return gcfg.get(
                "api_base", "https://generativelanguage.googleapis.com/v1beta"
            )
        return "agy://local"
    return server_url(acfg["llm"])


def read_cache(cache: str | Path, key: str) -> dict[str, Any] | None:
    """Cached reply JSON for ``key`` (``None`` on a miss), from ``cache`` under the
    results roots, newest first; an absolute folder is kept as is."""
    try:
        return json.loads(config.find(Path(cache) / f"{key}.json").read_text())
    except FileNotFoundError:
        return None


def write_cache(cache: str | Path, key: str, data: dict[str, Any]) -> None:
    """Write ``data`` to ``<cache>/<key>.json`` under ``RESULTS_DIR``, exclusively."""
    folder = config.RESULTS_DIR / cache
    path = folder / f"{key}.json"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        try:
            with open(path, "x") as handle:
                json.dump(data, handle)
        except FileExistsError:
            pass


def json_call(text: str, names: set[str]) -> list[dict[str, Any]]:
    """A tool call written as one JSON object in the text ({"tool", "arguments"})."""
    match = re.search(r"\{.*\}", text, re.S)
    try:
        obj = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return []
    name = obj.get("tool") or obj.get("name")
    args = obj.get("arguments", {})
    return [{"name": name, "arguments": args}] if name in names else []


class OllamaLLM(LLM):
    """A model served by Ollama (``/api/chat``), temperature and seed fixed.

    Args:
        cfg: ``agents.toml [llm]`` (model, base_url, options, rates, cache folder).
    """

    name = "ollama"
    tokens = "counted"  # the server's own prompt_eval_count and eval_count

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg, self.model = cfg, cfg["model"]
        self.rates = cfg["rates"][self.model]
        self.cache = cfg["cache_dir"]  # under the results roots; absolute: as is
        self.role = ""

    def chat(
        self, messages: list[dict], tools: list[dict], options: dict | None = None
    ) -> Reply:
        opts = self.cfg["options"] | (options or {})
        think = opts.pop("think", "")
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": opts,
        }
        if think:
            body["think"] = think
        key = hashlib.blake2b(
            json.dumps(body, sort_keys=True).encode(), digest_size=12
        ).hexdigest()
        cached = read_cache(self.cache, key) if self.cfg.get("cache", True) else None
        if cached is not None:
            data = cached
        else:
            data = self._post(body | {"keep_alive": self.cfg["keep_alive"]})
            if self.cfg.get("cache", True):
                write_cache(self.cache, key, data)
        if "error" in data:  # an HTTP error answer; cached, so a replay matches
            raise RuntimeError(f"LLM server answered {data['error']}")
        msg = data["message"]
        calls = [
            {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
            for c in msg.get("tool_calls") or []
        ]
        names = {t["function"]["name"] for t in tools}
        text = msg.get("content", "")
        calls = calls or json_call(text, names)
        reply = Reply(
            text,
            calls,
            data.get("prompt_eval_count", 0),
            data.get("eval_count", 0),
            key,
            thinking=msg.get("thinking", ""),
        )
        done = data.get("done_reason", "")
        reply = charge(self, reply, self.rates, self.role, done)
        if (
            done == "length"
            and not text.strip()
            and not calls
            and self.role != "compact"
        ):
            error = f"reply cut off at num_predict ({reply.gen_tokens} tokens), empty"
            self.log("error", tool="", error=error, harness=False)
        return reply

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        """POST with retries; a server that stays down stops the run."""
        cfg, wait, url = self.cfg, self.cfg["retry_wait_s"], server_url(self.cfg)
        headers = {"Content-Type": "application/json"}
        token = os.environ.get(
            "LLM_REMOTE_TOKEN"
        )  # read per call: never kept or logged
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(
            url.rstrip("/") + "/api/chat",
            data=json.dumps(body).encode(),
            headers=headers,
        )
        for attempt in range(cfg["retries"] + 1):
            try:
                with urllib.request.urlopen(request, timeout=cfg["timeout_s"]) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as error:  # an answer (temperature 0, seed)
                if error.code not in NO_ANSWER:
                    text = error.read().decode(errors="replace")[:1000]
                    return {"error": f"HTTP {error.code}: {text}"}
                failure = error
            except (
                OSError,
                http.client.HTTPException,
            ) as error:  # down, reset mid-reply
                failure = error
            if attempt == cfg["retries"]:  # the server stays down: stop the run
                raise InfrastructureError(f"LLM server {url}: {failure}") from failure
            time.sleep(wait)
            wait *= 2
        raise AssertionError("unreachable")


class StubLLM(LLM):
    """No calls: a fixed policy over the JSON input, for tests and smoke runs.

    With ``review`` offered it keeps every pending claim; with ``claim`` offered it
    claims the strongest finding (|z| >= 3); with ``compare`` offered it compares the
    first trip (or depth_resid on etch chambers). After a tool result it replies with
    that result; without tools (the compact agent) it says "nothing to report".
    Tokens are estimated from characters; seconds use the stub's rates.
    """

    name = "stub"
    tokens = "estimated"  # from characters (CHARS_PER_TOKEN)

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.model, self.rates, self.role = "stub", cfg["rates"]["stub"], ""

    def chat(
        self, messages: list[dict], tools: list[dict], options: dict | None = None
    ) -> Reply:
        names = {t["function"]["name"] for t in tools}
        last = messages[-1]
        live = json.loads(last["content"]) if last["role"] == "user" and names else {}
        text, calls = "nothing to report", []
        if last["role"] == "tool":
            text = last["content"][:500]
        elif "review" in names:
            calls = [
                {
                    "name": "review",
                    "arguments": {
                        "claim_id": c["claim_id"],
                        "decision": "keep",
                        "reason": "stub",
                    },
                }
                for c in live.get("pending", [])
            ]
        elif "claim" in names:
            strong = [f for f in live.get("findings", []) if abs(f["z"]) >= 3]
            if strong:
                best = max(strong, key=lambda f: abs(f["z"]))
                args = {
                    k: best[k]
                    for k in ("view", "column", "entity_type", "entity_id", "since_h")
                }
                calls = [
                    {
                        "name": "claim",
                        "arguments": args | {"direction": 1 if best["z"] > 0 else -1},
                    }
                ]
        elif "compare" in names:
            trip = (live.get("trips") or [{}])[0]
            args = {
                "view": trip.get("view", "depth"),
                "column": trip.get("column", "depth_resid"),
            }
            calls = [
                {"name": "compare", "arguments": args | {"entity_type": "etch_chamber"}}
            ]
        prompt = sum(len(str(m.get("content", ""))) for m in messages) + len(
            json.dumps(tools)
        )
        reply = Reply(
            text,
            calls,
            prompt // CHARS_PER_TOKEN,
            (len(text) + len(json.dumps(calls))) // CHARS_PER_TOKEN,
        )
        return charge(self, reply, self.rates, self.role)
