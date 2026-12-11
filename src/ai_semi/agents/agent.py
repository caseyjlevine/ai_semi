"""One agent (a role, its fixed text, tools and model) and the team's budgets."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from ai_semi.agents.conversation import Conversation
from ai_semi.config import CONFIG_DIR
from ai_semi.interfaces import LLM, Tool
from ai_semi.types import InfrastructureError

if TYPE_CHECKING:
    from ai_semi.agents.team import AgentTeam

HOURS_PER_WEEK = 168.0
GRADES = ((4.0, "strong"), (2.0, "weak"))  # |z| at or above; below: no_evidence


def grade(z: float | None) -> str:
    """A tool result's grade (explorer contract) from its |z|; "ok" without one."""
    if z is None:
        return "ok"
    return next((name for bound, name in GRADES if abs(z) >= bound), "no_evidence")


def schema(tool: Tool) -> dict[str, Any]:
    """A tool in Ollama's native function format (no per-parameter prose)."""
    props = {k: {"type": v} for k, v in tool.params.items()}
    params = {"type": "object", "properties": props}
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": params,
        },
    }


def answer(call: dict[str, Any], out: str) -> dict[str, Any]:
    """A tool's answer to one call, as a message."""
    return {"role": "tool", "content": out, "tool_name": str(call["name"])}


def fixed_text(role: str, tools: list[Tool]) -> str:
    """All the fixed text a role reads: its role text, then one line per tool."""
    text = (CONFIG_DIR / "roles" / f"{role}.md").read_text().strip()
    return text + "\n\n" + "\n".join(f"{t.name}: {t.description}" for t in tools)


class Budgets:
    """Agent budgets (``agents.toml [budgets]``): trigger wakes per week (a quarter
    open at the start, refilled continuously; or uncapped), LLM calls per shift, tool
    calls and tokens per wake, and scripts per run. Sweeps always run."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.wakes = cfg["trigger_wakes_per_week"] / 4.0
        self.refilled_h, self.shift = 0.0, -1
        self.calls_in_shift = self.tool_calls = self.tokens = self.scripts = 0
        self._role = ""

    def trigger(self, now_h: float) -> bool:
        """Take one trigger wake if any is left (always, when uncapped)."""
        if not self.cfg.get("cap_trip_wakes", True):
            return True
        per_week = self.cfg["trigger_wakes_per_week"]
        gained = (now_h - self.refilled_h) * per_week / HOURS_PER_WEEK
        self.wakes, self.refilled_h = min(per_week, self.wakes + gained), now_h
        if self.wakes < 1.0:
            return False
        self.wakes -= 1.0
        return True

    def start(self, now_h: float) -> None:
        """A wake begins: per-wake counts reset, and per-shift ones on a new shift."""
        shift = int(now_h // self.cfg["shift_h"])
        if shift != self.shift:
            self.shift, self.calls_in_shift = shift, 0
        self.tool_calls = self.tokens = 0
        self._role = ""

    def start_role(self, role: str) -> None:
        """Begin one role's turn; reset wake token/tool counts if per-role enabled."""
        self._role = role
        if self.cfg.get("per_role_wake_budget", False):
            self.tool_calls = self.tokens = 0

    def refuse_call(self) -> str:
        """Why another LLM call is refused ("" if allowed); counts it if allowed."""
        cfg = self.cfg
        if self.calls_in_shift >= cfg["llm_calls_per_shift"]:
            return "llm calls per shift"
        if self.tokens >= cfg["tokens_per_wake"]:
            return "tokens per wake"
        self.calls_in_shift += 1
        return ""

    def tool(self) -> bool:
        """Take one tool call of this wake (or of this role when overridden)."""
        self.tool_calls += 1
        role_caps = self.cfg.get("role_tool_calls") or {}
        limit = role_caps.get(
            getattr(self, "_role", ""), self.cfg["tool_calls_per_wake"]
        )
        return self.tool_calls <= limit

    def script(self) -> bool:
        """Take one script claim of this run."""
        self.scripts += 1
        return self.scripts <= self.cfg["scripts_per_run"]


class Agent:
    """One role of the team.

    Args:
        role: Role name (its text is ``configs/roles/<role>.md``).
        tools: The role's tools.
        llm: The model.
    """

    def __init__(self, role: str, tools: list[Tool], llm: LLM) -> None:
        self.role, self.tools, self.llm = role, tools, llm
        self.text = fixed_text(role, tools)

    def run(
        self, team: AgentTeam, live: dict[str, Any], extra: list[Tool]
    ) -> tuple[str, float]:
        """One turn: call tools until the model replies in text or a budget ends it.

        Returns:
            The final text and the thinking time, s.
        """
        tools = {t.name: t for t in [*self.tools, *extra]}
        schemas = [schema(t) for t in tools.values()]
        talk = team.talks.get(self.role) or Conversation(self.role, self.text)
        talk.begin({"role": "user", "content": json.dumps(live, default=str)}, team)
        text, think_s = "", 0.0
        tool_outs: list[str] = []
        team.role, self.llm.role = self.role, self.role
        team.budgets.start_role(self.role)
        while True:
            refused = team.budgets.refuse_call()
            if refused:
                team.log("budget", role=self.role, refused=refused)
                said_out = (
                    (f"{text}\n" + "\n".join(tool_outs[-2:])).strip()
                    if tool_outs
                    else text
                )
                return said_out, think_s
            think_s += talk.fit(team)
            self.llm.known = talk.counted
            reply = self.llm.chat(talk.messages, schemas)
            talk.seen(reply)
            think_s += reply.think_s
            team.budgets.tokens += reply.prompt_tokens + reply.gen_tokens
            text = reply.text
            calls = [
                {"function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in reply.tool_calls
            ]
            said = {"role": "assistant", "content": text}
            if calls:  # harmony (gpt-oss): thinking goes back only within a tool chain
                said |= {"tool_calls": calls}
                said |= {"thinking": reply.thinking} if reply.thinking else {}
            talk.add(said, team, reply.thinking)
            if not calls:
                return text, think_s
            max_chars = team.acfg["team"]["max_result_chars"]
            for i, call in enumerate(reply.tool_calls):
                if not team.budgets.tool():
                    team.log("budget", role=self.role, refused="tool calls per wake")
                    for left in reply.tool_calls[i:]:  # every call keeps an answer
                        talk.add(answer(left, "refused: tool calls per wake"), team)
                    said_out = (
                        (f"{text}\n" + "\n".join(tool_outs[-2:])).strip()
                        if tool_outs
                        else text
                    )
                    return said_out, think_s
                out = self._call(team, tools.get(call["name"]), call)[:max_chars]
                tool_outs.append(out)
                talk.add(answer(call, out), team)

    def _call(self, team: AgentTeam, tool: Tool | None, call: dict[str, Any]) -> str:
        """One guarded tool call, logged once as ``tool_call`` (result "error")."""
        team.call_no += 1
        team.call_extra = {}
        args = call.get("arguments") or {}
        head = {
            "call_id": team.call_no,
            "role": self.role,
            "tool": str(call.get("name")),
        }
        try:
            if tool is None:
                raise ValueError(f"no tool {call.get('name')!r} for {self.role}")
            if isinstance(args, str):
                args = json.loads(args)
            team.calling = {
                "tool_call": team.call_no,
                "tool": head["tool"],
                "args": args,
            }
            out = tool.call(dict(args), team)
            result = grade(team.call_extra.get("z"))
        except InfrastructureError:
            raise
        except Exception as error:  # untrusted: logged once, as this tool_call
            out, result = f"error: {type(error).__name__}: {error}", "error"
        team.calling = {}  # code runs after this are the checker's
        args_text = json.dumps(args, default=str)[:1000]
        extra = team.call_extra
        team.log(
            "tool_call",
            **head,
            args=args_text,
            entity_id=extra.get("entity_id"),
            result=result,
            out=out[:2000],
            **({"series": extra["series"]} if "series" in extra else {}),
        )
        return out
