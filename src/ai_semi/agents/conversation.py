"""A role's conversation: kept for the run when carried, compacted at 80% of
the window by a compact agent that starts clean, and written word for word to the arm's
``transcript.jsonl`` as each message is added (with the model's thinking).

The agents do not start from scratch at every wake-up: a role carries its conversation
on, and once it reaches 80% of the context window the compact agent cuts it down to
``compact_to`` of a window.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ai_semi.types import InfrastructureError, Reply

if TYPE_CHECKING:
    from ai_semi.agents.agent import Agent
    from ai_semi.agents.team import AgentTeam

HIGH_CHARS_PER_TOKEN = 3  # uncounted text, for the 80% test: errs towards early
CHARS_PER_TOKEN = 4  # a summary's size, for the compact_to test (and the limit asked)
MARGIN = 512  # tokens left free in the compact call's window
THINK_ROOM = 2048  # the least room, tokens, the compact agent gets to think
ASK_SHARE = 0.9  # share of the checked limit asked: 2c's search retry ran 3% over
SUMMARY_HEAD = "Summary of your earlier work, by the compact agent:\n\n"


def estimate(messages: list[dict[str, Any]]) -> int:
    """Tokens of messages the server hasn't counted (3 characters a token: high)."""
    return (
        sum(len(json.dumps(m, default=str)) for m in messages) // HIGH_CHARS_PER_TOKEN
    )


def render(messages: list[dict[str, Any]]) -> str:
    """Messages as text for the compact agent: who, what was said, tool calls."""
    parts = []
    for m in messages:
        calls = [
            json.dumps(c["function"], default=str) for c in m.get("tool_calls", [])
        ]
        said = "\n".join([m["content"], *(f"calls {c}" for c in calls)]).strip()
        parts.append(f"[{m.get('tool_name') or m['role']}]\n{said}")
    return "\n\n".join(parts)


def failure(reply: Reply, room: int, limit: int) -> str:
    """Why a compact reply can't be used ("" if it can)."""
    if not reply.text.strip():
        return "empty summary"
    if reply.cut:  # agy's reader stopped it past the limit
        return f"summary cut at the {limit}-token cap"
    if reply.gen_tokens >= room:
        return f"summary cut off at {room} tokens"
    size = len(reply.text) // CHARS_PER_TOKEN
    return f"summary of about {size} tokens, over {limit}" if size > limit else ""


def keep_under(limit: int) -> str:
    """The compact message's last words: a share of what ``failure()`` allows."""
    chars = int(ASK_SHARE * limit * CHARS_PER_TOKEN)
    return f"Keep your summary under {chars} characters."


def provider_options(acfg: dict[str, Any], role: str = "") -> dict[str, Any]:
    """Active provider ``options`` for ``acfg`` (and optional ``role_llm`` override)."""
    spec = acfg.get("role_llm", {}).get(role) if role else None
    provider = (
        spec
        if isinstance(spec, str)
        else (spec.get("llm") if isinstance(spec, dict) else None)
    ) or acfg["team"]["llm"]
    base = (
        acfg["gemini"]["options"]
        if provider == "gemini" and "gemini" in acfg
        else acfg["llm"]["options"]
    )
    extra = spec.get("options", {}) if isinstance(spec, dict) else {}
    return base | extra


def role_window(acfg: dict[str, Any]) -> int:
    """Role conversation window, tokens (``team.window`` when > 0, else ``num_ctx``)."""
    return int(acfg["team"].get("window") or provider_options(acfg)["num_ctx"])


def carried(agents: list[Agent], acfg: dict[str, Any]) -> dict[str, Conversation]:
    """One conversation per role for the whole run.

    Raises:
        ValueError: The window can't hold 80% of itself plus a reply.
    """
    options, at = provider_options(acfg), acfg["team"]["compact_at"]
    server_ctx, win = options["num_ctx"], role_window(acfg)
    if acfg["team"].get("window", 0) > 0:
        need = max(win, math.ceil(at * win + options["num_predict"]))
    else:
        need = round(options["num_predict"] / (1.0 - at))
    if server_ctx < need:
        raise ValueError(
            f"carried_context needs num_ctx >= {need} ({at:.0%} of window {win} plus "
            f"num_predict {options['num_predict']}); got {server_ctx}"
        )
    return {a.role: Conversation(a.role, a.text, carried=True) for a in agents}


class Conversation:
    """One role's messages: for one wake, or for the run when carried.

    Args:
        role: The role.
        system: Its fixed text, the first message.
        carried: Kept across wakes and compacted (``carried_context``).
    """

    def __init__(self, role: str, system: str, carried: bool = False) -> None:
        self.role, self.carried = role, carried
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        self.starts: list[int] = []  # each kept wake's brief
        self.summary: dict[str, Any] | None = None  # the last good one
        self.counted = self.counted_len = 0  # the server's count at the last call
        self.n = 0  # transcript lines of this role

    def begin(self, brief: dict[str, Any], team: AgentTeam) -> None:
        """A wake: earlier thinking leaves the context (harmony), the brief joins."""
        if self.n == 0:
            self.write(team, {"message": self.messages[0]})
        for message in self.messages:
            message.pop("thinking", None)
        self.starts.append(len(self.messages))
        self.add(brief, team)

    def add(self, message: dict[str, Any], team: AgentTeam, thinking: str = "") -> None:
        """Append a message; the transcript also gets the reply's thinking."""
        self.messages.append(message)
        self.write(
            team, {"message": message | ({"thinking": thinking} if thinking else {})}
        )

    def write(self, team: AgentTeam, record: dict[str, Any]) -> None:
        """One line of the arm's transcript (none without a run folder)."""
        if team.ctx is None or team.ctx.folder is None:
            return
        line = {"t_h": team.now_h, "role": self.role, "n": self.n} | record
        with (Path(team.ctx.folder) / "transcript.jsonl").open("a") as handle:
            handle.write(json.dumps(line, default=str) + "\n")
        self.n += 1

    def seen(self, reply: Reply) -> None:
        """The server's count of the prompt just sent: the 80% test's anchor."""
        if self.carried:
            self.counted, self.counted_len = reply.context_tokens, len(self.messages)

    def size(self) -> int:
        """Tokens of the context: counted by the server, plus an estimate since."""
        return self.counted + estimate(self.messages[self.counted_len :])

    def fit(self, team: AgentTeam) -> float:
        """Compact the wakes before this one if the context is at 80% of the window.

        Returns:
            The compact call's thinking time, s (charged in full, outside budgets).
        """
        cfg, window = team.acfg["team"], role_window(team.acfg)
        before = self.size()
        if not self.carried or before < cfg["compact_at"] * window:
            return 0.0
        from ai_semi.agents.agent import fixed_text

        limit, now = int(cfg["compact_to"] * window), self.starts[-1]
        talk = render(self.messages[1:now])
        ask = f"Role: {self.role}.\n\n{talk}\n\n{keep_under(limit)}"  # limit last
        request = [
            {"role": "system", "content": fixed_text("compact", [])},
            {"role": "user", "content": ask},
        ]
        request, reply, error, think_s, cut = self._compact(
            team, request, before, limit
        )
        if error:
            team.log("error", tool="compact", error=error[:500], harness=False)
            self._trim(limit)
        else:
            assert reply is not None
            self.summary = {
                "role": "user",
                "content": SUMMARY_HEAD + reply.text.strip(),
            }
            self.messages = [self.messages[0], self.summary, *self.messages[now:]]
            self.starts = [s - now + 2 for s in self.starts if s >= now]
        self.counted = self.counted_len = 0
        record = {
            "ok": not error,
            "fallback": "trim" if error else "",
            "cut_at_cap": cut,
        }
        record |= {"tokens_before": before, "tokens_after": self.size()}
        team.log("compact", role=self.role, **record)
        out = {"content": reply.text, "thinking": reply.thinking} if reply else {}
        self.write(team, {"compact": record | {"in": request, "out": out}})
        if not error:
            self.write(team, {"message": self.summary})
        return think_s

    def _compact(
        self,
        team: AgentTeam,
        request: list[dict[str, Any]],
        before: int,
        limit: int,
    ) -> tuple[list[dict[str, Any]], Reply | None, str, float, bool]:
        """Run the compact call (one retry on failure) within server ``num_ctx``; and
        whether a reply was cut at the cap."""
        server_ctx = provider_options(team.acfg, "compact")["num_ctx"]
        room = server_ctx - before - estimate(request[:1]) - MARGIN
        if room < limit + THINK_ROOM:
            return request, None, f"no room to compact: {room} tokens free", 0.0, False
        reply, error = self._ask(team, request, room, limit)
        think_s, cut = (reply.think_s, reply.cut) if reply else (0.0, False)
        if not error:
            return request, reply, "", think_s, False
        if cut:  # live check: both retries of a cut summary were cut again
            return request, reply, error, think_s, True
        note = (
            f"\n\nPrevious summary failed ({error}). Write only the plain-text "
            f"summary. {keep_under(limit)}"
        )
        retry_room = room - estimate([{"content": note}])
        if retry_room >= limit + THINK_ROOM:
            retry_req = [
                request[0],
                {"role": "user", "content": request[1]["content"] + note},
            ]
            reply2, error2 = self._ask(team, retry_req, retry_room, limit, retry=True)
            think_s += reply2.think_s if reply2 else 0.0
            return (
                retry_req,
                reply2,
                error2,
                think_s,
                cut or bool(reply2 and reply2.cut),
            )
        return request, reply, error, think_s, cut

    def _ask(
        self,
        team: AgentTeam,
        request: list[dict],
        room: int,
        limit: int,
        retry: bool = False,
    ) -> tuple[Reply | None, str]:
        """The compact call: no tools, capped reply tokens, and optional low think."""
        cfg, llm = team.acfg["team"], team.llms.get("compact", team.llm)
        cap = min(room, int(cfg.get("compact_predict", room)))
        if not getattr(llm, "caps_output", True):  # agy: its reader stops at the limit
            cap = min(cap, limit)
        opts: dict[str, Any] = {"num_predict": cap}
        if cfg.get("compact_think"):
            opts["think"] = cfg["compact_think"]
        if retry:
            opts["seed"] = provider_options(team.acfg, "compact")["seed"] + 1
        role = llm.role
        llm.role, llm.known = "compact", 0
        try:
            reply = llm.chat(request, [], opts)
        except InfrastructureError:
            raise
        except Exception as error:  # an answered error or a bad reply: the fallback
            return None, f"{type(error).__name__}: {error}"
        finally:
            llm.role = role
        capped = cap if getattr(llm, "caps_output", True) else math.inf  # agy: none
        return reply, failure(reply, capped, limit)

    def _trim(self, limit: int) -> None:
        """The fallback: instructions, the last good summary, and the newest whole
        wakes within ``limit`` tokens (always the current one). The transcript keeps
        the rest."""
        now = keep = self.starts[-1]
        for start in reversed(self.starts[:-1]):
            if estimate(self.messages[start:now]) > limit:
                break
            keep = start
        head = [self.messages[0], *([self.summary] if self.summary else [])]
        self.starts = [s - keep + len(head) for s in self.starts if s >= keep]
        self.messages = head + self.messages[keep:]
