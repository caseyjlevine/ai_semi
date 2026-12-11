"""Google Gemini via the Antigravity CLI (``agy``), behind the ``LLM`` interface.

Its own package: the transport (here), the text tool protocol (``agy``)
and the 90% quota pause guard (``quota``). Unlike Ollama, tools go out as a text
block, replies are parsed by hand, and prompt tokens are estimated (``tokens``).
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import selectors
import subprocess
import time
from collections.abc import Callable
from typing import Any

from ai_semi.agents.conversation import CHARS_PER_TOKEN
from ai_semi.agents.gemini.agy import (
    DENY_TOOLS,
    MAX_BURST_RETRIES,
    QUOTA_MARKERS,
    estimate_tokens,
    format_delta,
    format_prompt,
    parse_agent_reply,
    rest_generate,
    strip_thinking,
)
from ai_semi.agents.gemini.quota import (
    EMPTY_CWD,
    QuotaGuard,
    check_usage,
    empty_cwd,
    parse_usage,
    stderr_note,
)
from ai_semi.agents.llm import charge, read_cache, write_cache
from ai_semi.config import load
from ai_semi.interfaces import LLM
from ai_semi.types import InfrastructureError, Reply

__all__ = [
    "EMPTY_CWD",
    "GeminiLLM",
    "QuotaGuard",
    "check_usage",
    "format_delta",
    "format_prompt",
    "parse_agent_reply",
    "parse_usage",
]


class _AgyStream:
    """One persistent ``agy --input-format stream-json`` subprocess for a role."""

    def __init__(
        self, agy_bin: str, model: str, popen_fn: Callable[..., Any] | None = None
    ) -> None:
        self.cmd = [
            agy_bin,
            "--model",
            model,
            "--disable-slash-commands",
            "--settings",
            DENY_TOOLS,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
        ]
        spawn = popen_fn or (lambda *a, **k: subprocess.Popen(*a, **k))
        self.proc = spawn(
            self.cmd,
            cwd=empty_cwd(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.sent: list[dict[str, Any]] = []
        self.tools: list[dict[str, Any]] = []
        self.harness_overhead = self.turns = self.cum_in = self.cum_out = 0
        self._buf = bytearray()

    def can_reuse(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> bool:
        if self.proc is None or self.proc.poll() is not None or self.turns == 0:
            return False
        if (
            tools != self.tools
            or len(messages) <= len(self.sent)
            or strip_thinking(messages[: len(self.sent)]) != self.sent
        ):
            return False
        delta = messages[len(self.sent) :]
        return bool(
            delta[1:] if delta and delta[0].get("role") == "assistant" else delta
        )

    def send(
        self,
        prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_s: float,
        cap: int | None = None,
    ) -> dict[str, Any]:
        """One turn. With ``cap``, the reply stops once its text passes ``cap`` tokens
        (``cut``; agy takes no output cap); the caller then closes agy."""
        assert self.proc is not None and self.proc.stdin is not None
        line = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"
        self.proc.stdin.write(
            line if isinstance(self.proc.stdin, io.TextIOBase) else line.encode()
        )
        self.proc.stdin.flush()
        deadline, step_usage = time.monotonic() + timeout_s, None
        text_parts, think_parts, shown = [], [], 0
        while True:
            raw_line = self._readline(deadline, timeout_s)
            if not raw_line.strip():
                continue
            ev = json.loads(raw_line)
            if ev.get("event") == "step_update":
                su = ev.get("step_update") or {}
                if su.get("step_type") == "agent_response":
                    text_parts.append(str(su.get("text_delta") or ""))
                    think_parts.append(
                        str(su.get("thinking_delta") or su.get("thought_delta") or "")
                    )
                    shown += len(text_parts[-1])
                    if cap is not None and shown // CHARS_PER_TOKEN > cap:
                        text = "".join(text_parts)  # as the size check counts it
                        out = {"response": text, "thinking": "".join(think_parts)}
                        tokens = len(text) // CHARS_PER_TOKEN
                        return out | {"raw_ctx": 0, "out_tokens": tokens, "cut": True}
                    if su.get("state") == "DONE" and isinstance(su.get("usage"), dict):
                        step_usage = su["usage"]
            elif ev.get("event") == "result":
                res = ev.get("result") or ev
                if res.get("status") != "SUCCESS":
                    raise RuntimeError(
                        f"agy status {res.get('status')}: {res.get('error') or res}"
                    )
                ru = res.get("usage") or {}
                in_tok = (
                    int(step_usage.get("input_tokens", 0))
                    if step_usage
                    else max(0, int(ru.get("input_tokens", 0)) - self.cum_in)
                )
                cache_tok = int((step_usage or ru).get("cache_read_tokens", 0))
                out_tok = (
                    int(step_usage.get("output_tokens", 0))
                    if step_usage
                    else max(0, int(ru.get("output_tokens", 0)) - self.cum_out)
                )
                self.cum_in = int(ru.get("input_tokens", self.cum_in + in_tok))
                self.cum_out = int(ru.get("output_tokens", self.cum_out + out_tok))
                self.turns += 1
                self.sent = copy.deepcopy(strip_thinking(messages))
                self.tools = copy.deepcopy(tools)
                resp = res.get("response")
                thought = int((step_usage or ru).get("thinking_tokens", 0))
                return {
                    "response": str(resp if resp is not None else "".join(text_parts)),
                    "thinking": "".join(think_parts) or str(res.get("thinking") or ""),
                    "raw_ctx": in_tok + cache_tok,
                    "out_tokens": out_tok,
                    "thinking_tokens": thought,
                }

    def _readline(self, deadline: float, timeout_s: float) -> str:
        assert self.proc is not None and self.proc.stdout is not None
        out = self.proc.stdout
        try:
            fd = out.fileno()
        except (AttributeError, OSError, io.UnsupportedOperation):
            raw = out.readline()
            text = raw.decode(errors="replace") if isinstance(raw, bytes) else str(raw)
            if not text:
                raise EOFError("agy stream closed stdout before result") from None
            return text
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_READ)
            while b"\n" not in self._buf:
                left = deadline - time.monotonic()
                if left <= 0 or not sel.select(left):
                    raise subprocess.TimeoutExpired(self.cmd, timeout_s)
                chunk = os.read(fd, 65536)
                if not chunk:
                    raise EOFError("agy stream closed stdout before result")
                self._buf.extend(chunk)
        idx = self._buf.index(b"\n") + 1
        line = bytes(self._buf[:idx]).decode(errors="replace")
        del self._buf[:idx]
        return line

    def close(self) -> None:
        if self.proc is None:
            return
        proc, self.proc = self.proc, None
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        if proc.poll() is None:
            for kill in (False, True):
                try:
                    (proc.kill if kill else proc.terminate)()
                    proc.wait(timeout=2.0)
                    break
                except (OSError, subprocess.SubprocessError):
                    pass


class GeminiLLM(LLM):
    """Google Gemini backed by ``agy`` (or stdlib REST when ``backend = 'rest'``)."""

    name = "gemini"
    tokens = "estimated"  # prompt: a character floor, less agy's own harness tokens

    def __init__(self, cfg: dict[str, Any], quota: QuotaGuard | None = None) -> None:
        defaults = load("agents")
        self.cfg = defaults["gemini"] | cfg
        self.model = self.cfg["model"]
        # The server caps output only on REST; on agy the reader stops a reply without
        # tools (the compact agent's) past num_predict
        self.caps_output = self.cfg.get("backend", "agy") == "rest"
        rates = self.cfg.get("rates") or defaults["llm"]["rates"]
        self.rates = rates.get(self.model) or rates["gemini-4-neon-medium"]
        self.cache, self.role = self.cfg["cache_dir"], ""
        self._streams: dict[str, _AgyStream] = {}
        self._sleep = self.cfg.get("sleep_fn", time.sleep)
        self._on_pause: Callable[[], None] = self.cfg.get("on_pause") or self.close
        self.quota = quota or QuotaGuard(
            self.cfg["agy_bin"],
            self.cfg["max_usage_frac"],
            self.cfg["usage_check_every"],
            self.cfg["poll_s"],
            usage_fn=self.cfg.get("usage_fn"),
            sleep_fn=self._sleep,
        )

    def close(self) -> None:
        for stream in list(self._streams.values()):
            stream.close()
        self._streams.clear()

    def chat(
        self, messages: list[dict], tools: list[dict], options: dict | None = None
    ) -> Reply:
        opts = self.cfg["options"] | (options or {})
        think = opts.pop("think", "")
        body = {
            "provider": "gemini",
            "model": self.model,
            "role": self.role,
            "messages": messages,
            "tools": tools,
            "options": opts,
        }
        if think:
            body["think"] = think
        key = hashlib.blake2b(
            json.dumps(body, sort_keys=True, default=str).encode(), digest_size=12
        ).hexdigest()
        data = read_cache(self.cache, key) if self.cfg.get("cache", True) else None
        if data is None:
            data = self._call(messages, tools, opts)
            if self.cfg.get("cache", True):
                write_cache(self.cache, key, data)
        msg = data["message"]
        calls = [
            {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
            for c in msg.get("tool_calls") or []
        ]
        reply = Reply(
            msg.get("content", ""),
            calls,
            data.get("prompt_eval_count", 0),
            data.get("eval_count", 0),
            key,
            thinking=msg.get("thinking", ""),
            cut=data.get("done_reason") == "length",
        )
        return charge(
            self, reply, self.rates, self.role, data.get("done_reason", "stop")
        )

    def _call(
        self, messages: list[dict], tools: list[dict], opts: dict[str, Any]
    ) -> dict[str, Any]:
        json_mode = bool(tools) and self.role != "compact"
        if self.cfg.get("backend", "agy") == "rest":
            return rest_generate(self.cfg, self.model, messages, tools, opts, json_mode)
        self.quota.before_call(self._on_pause, self.log)
        attempt = burst = 0
        wait = float(self.cfg["retry_wait_s"])
        while True:
            try:
                raw = (
                    self._stream_turn(messages, tools)
                    if json_mode
                    else self._one_turn(messages, tools, opts.get("num_predict"))
                )
                allowed = {t["function"]["name"] for t in tools if "function" in t}
                text, calls = (
                    parse_agent_reply(raw["response"], allowed)
                    if json_mode
                    else (raw["response"].strip(), [])
                )
                prompt_tok = max(
                    estimate_tokens(messages, tools), raw["raw_ctx"] - raw["overhead"]
                )
                return {
                    "message": {
                        "content": text,
                        "tool_calls": [{"function": c} for c in calls],
                        "thinking": raw["thinking"],
                    },
                    "prompt_eval_count": prompt_tok,
                    "eval_count": max(1, raw["out_tokens"]),
                    "done_reason": "length" if raw.get("cut") else "stop",
                }
            except Exception as err:
                if old := self._streams.pop(self.role or "_default", None):
                    old.close()
                if self.quota.check_and_wait(self._on_pause, self.log):
                    wait = float(self.cfg["retry_wait_s"])
                    continue
                if (
                    any(m in str(err).lower() for m in QUOTA_MARKERS)
                    and burst < MAX_BURST_RETRIES
                ):
                    burst += 1
                    stderr_note(f"GeminiLLM burst rate-limit ({err}); waiting {wait}s")
                    self._sleep(wait)
                    wait = min(float(self.cfg["poll_s"]), max(1.0, wait * 1.5))
                    continue
                if attempt >= self.cfg["retries"]:
                    raise InfrastructureError(
                        f"Gemini agy ({self.model}): {err}"
                    ) from err
                self._sleep(wait)
                wait, attempt = wait * 2, attempt + 1

    def _one_turn(
        self, messages: list[dict], tools: list[dict], cap: int | None
    ) -> dict[str, Any]:
        """A call without tools (the compact agent's): a fresh agy for one turn,
        stopped past ``cap`` tokens, then closed (stopped, it is mid-reply)."""
        stream = _AgyStream(self.cfg["agy_bin"], self.model, self.cfg.get("popen_fn"))
        try:
            prompt = format_prompt(messages, tools, False)
            out = stream.send(prompt, messages, tools, self.cfg["timeout_s"], cap)
        finally:
            stream.close()
        overhead = max(0, out["raw_ctx"] - estimate_tokens(messages, tools))
        shown = out["out_tokens"] - out.get("thinking_tokens", 0)  # the summary's
        return out | {"overhead": overhead, "out_tokens": max(1, shown)}

    def _stream_turn(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        role_key, est = self.role or "_default", estimate_tokens(messages, tools)
        stream = self._streams.get(role_key)
        if stream is not None and stream.can_reuse(messages, tools):
            out = stream.send(
                format_delta(messages[len(stream.sent) :]),
                messages,
                tools,
                self.cfg["timeout_s"],
            )
            return out | {"overhead": stream.harness_overhead}
        if stream is not None:
            stream.close()
        stream = _AgyStream(self.cfg["agy_bin"], self.model, self.cfg.get("popen_fn"))
        self._streams[role_key] = stream
        out = stream.send(
            format_prompt(messages, tools, True), messages, tools, self.cfg["timeout_s"]
        )
        stream.harness_overhead = max(0, out["raw_ctx"] - est)
        return out | {"overhead": stream.harness_overhead}
