"""The agent team: a Method whose requests come from LLM agents' checked claims.

Every step it takes the rows, runs its watch charts (the SPC engine) and monitors, and
tests open claims on fresh windows. It wakes on the shift sweep, or on a trip while
trigger wakes are left. In a wake each role runs in order on a short JSON input; claims
go to the critic, then the checker. Accepted claims are its leads. Verdicts write cases,
promote scripts to the library and build monitors.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from ai_semi.agents import gpu
from ai_semi.agents.agent import Agent, Budgets
from ai_semi.agents.conversation import Conversation, carried
from ai_semi.agents.gemini import GeminiLLM, QuotaGuard
from ai_semi.agents.kept import INDEX, Kept, key
from ai_semi.agents.learning import brief, enrich_brief, learn, monitor_trips
from ai_semi.agents.llm import OllamaLLM, StubLLM
from ai_semi.agents.memory import CaseMemory, Monitors, ToolLibrary
from ai_semi.agents.past import PastTool, PastWork
from ai_semi.agents.sandbox import Sandbox
from ai_semi.agents.tools import (
    Claim,
    Compare,
    LibraryTool,
    RequestMetrology,
    Review,
    RunPython,
    SetThreshold,
    WorldModel,
)
from ai_semi.config import load, merge
from ai_semi.context import RunContext
from ai_semi.interfaces import LLM, Method
from ai_semi.methods.charts import ThresholdRule
from ai_semi.methods.checker import LIVE, Checker, Hypothesis
from ai_semi.methods.spc import SPC
from ai_semi.released import ReleasedTables
from ai_semi.traces import expand_values, trace_chain, value_slice
from ai_semi.types import Decision, InfrastructureError, Request, Row

LLMS = {cls.name: cls for cls in (StubLLM, OllamaLLM, GeminiLLM)}
TOOLS = {
    cls.name: cls
    for cls in (
        RunPython,
        Compare,
        Claim,
        Review,
        RequestMetrology,
        SetThreshold,
        WorldModel,
        PastTool,
    )
}
PIECES = ("monitors", "tool_library", "case_memory", "think_time", "watch_2sigma")


def _tools(names: list[str], on: set[str]) -> list[Any]:
    """A role's tools; model claims (and their GPU fit) add to the descriptions."""
    tools = [TOOLS[n]() for n in names if getattr(TOOLS[n], "feature", "") in {"", *on}]
    for tool in tools:
        for feature, extra in (
            ("model_claims", "with_models"),
            ("gpu_fit", "with_gpu"),
        ):
            tool.description += getattr(tool, extra, "") if feature in on else ""
    return tools


def _refresh_talks(team: AgentTeam) -> None:
    """Keep carried conversations' system prompts aligned with this run's tools."""
    if "carried_context" not in team.on:
        team.talks = {}
        return
    if not team.talks:
        team.talks = carried(team.agents, team.acfg)
        return
    for agent in team.agents:
        if agent.role in team.talks:
            team.talks[agent.role].messages[0]["content"] = agent.text
        else:
            team.talks[agent.role] = Conversation(agent.role, agent.text, carried=True)


def _wake_input(
    team: AgentTeam, why: str, trips: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build the JSON input for a wake and log recalled cases."""
    tcfg, now = team.acfg["team"], team.now_h
    first = trips[0] if trips else {"view": "depth", "column": "depth_resid"}
    kind = "etch_chamber"
    if "monitor_id" in first:
        kind = team.monitors.items[first["monitor_id"] - 1].hyp.entity_type
    cases = team.cases.recall(
        kind, first["view"], first["column"], tcfg["cases_recalled"]
    )
    open_ = [brief(c) for c in team.checker.claims.values() if c.status in LIVE]
    live = {
        "now_h": round(now, 2),
        "why": why,
        "trips": trips[:5],
        "claims": open_[-10:],
        "verdicts": team.verdicts[-5:],
        "cases": cases,
    }
    enrich_brief(team, now, trips, live)
    if cases:
        team.log("case_recall", lines=cases)
    return live, open_


def _build_llms(acfg: dict[str, Any], cache: bool) -> tuple[LLM, dict[str, LLM]]:
    """Build the default LLM and any per-role ``[role_llm]`` overrides."""
    team, role_llm = acfg["team"], acfg.get("role_llm", {})
    created: list[LLM] = []
    gcfg = acfg.get("gemini", {})
    quota: QuotaGuard | None = None

    def close_all() -> None:
        for inst in created:
            inst.close()

    def make_one(spec: str | dict[str, Any] | None) -> LLM:
        nonlocal quota
        extra = dict(spec) if isinstance(spec, dict) else {}
        provider = spec if isinstance(spec, str) else extra.pop("llm", team["llm"])
        if provider == "gemini" and LLMS[provider] is GeminiLLM:
            cfg = merge(gcfg, extra) | {
                "rates": acfg["llm"]["rates"],
                "cache": cache,
                "on_pause": close_all,
            }
            inst: LLM = GeminiLLM(cfg, quota=quota)
            quota = inst.quota  # the first one's guard, shared by every Gemini role
        else:
            base = acfg.get("gemini", {}) if provider == "gemini" else acfg["llm"]
            cfg = merge(base, extra) | {"rates": acfg["llm"]["rates"], "cache": cache}
            inst = LLMS[provider](cfg)
        created.append(inst)
        return inst

    default_llm = make_one(None)
    llms: dict[str, LLM] = {r: default_llm for r in (*team["roles"], "compact")}
    for role, spec in role_llm.items():
        if spec:
            llms[role] = make_one(spec)
    return default_llm, llms


def _run_code(
    self: AgentTeam, code: str, frame: pd.DataFrame | None = None, **model: Any
) -> dict[str, Any]:
    """Run agent code in the sandbox on a fresh snapshot (``model``: fit, state)."""
    if self.ctx is None or self.ctx.folder is None:
        return {"error": "no sandbox in this run (no run folder)"}
    if self.sandbox is None:
        box, folder = self.acfg["sandbox"], self.ctx.folder
        preload = box["preload"] if "model_claims" in self.on else []
        secret = self.kept_key or key(self.ctx.seed, folder)
        self.kept = self.kept or Kept(self.ctx.store("kept"), secret)
        work = self.ctx.store("sandbox_work")  # the jail's /data: not the record
        self.sandbox = Sandbox(work, box, preload, self.kept, trace_chain(Path(folder)))
    self.sandbox.snapshot(self.tables)
    cutoff = self.tables.as_of_h if math.isfinite(self.tables.as_of_h) else self.now_h
    model.setdefault("trace_cutoff_h", cutoff)
    about = {"arm": self.ctx.arm, "role": self.role, "t_h": self.now_h}
    about |= self.calling | model.pop("about", {})  # who, when, tool
    out = gpu.run(self, code, frame, about=about, **model)  # a fit: maybe on GPU
    if self.past is not None and self.calling.get("tool") == "run_python":
        self.past.code(self, out)
    return out


def _log(self: AgentTeam, kind: str, /, **data: Any) -> None:
    """Log an event; a claim or check also goes in the kept record."""
    Method.log(self, kind, **data)
    claim = self.checker.claims.get(data.get("claim_id"))
    if self.kept is not None and kind in ("claim", "check") and claim is not None:
        self.kept.note(kind, data, self.calling.get("tool_call"), claim.hyp)
    if self.past is not None and kind in ("claim", "check", "review"):
        self.past.note(self, kind, data)


def _derive(self: AgentTeam, hyp: Hypothesis, frame: pd.DataFrame) -> pd.DataFrame:
    """A script claim's column, computed in the sandbox (NaN where it fails)."""
    claim = self.checker.find(hyp)  # None while its null is built (register)
    about = {"tool": "checker", "claim_id": claim.claim_id if claim else None}
    sub, mask = value_slice(frame, hyp.since_h, self.cfg["checker"])
    out = self.run_code(hyp.script, sub, state=hyp.state, about=about)
    if claim is not None and self.kept is not None and self.kept.n:
        self.kept.by_claim[claim.claim_id] = f"{self.kept.n:06d}"
    values = expand_values(frame, mask, out.get("values"))
    if out.get("error") or values is None or len(values) != len(frame):
        got = len(out.get("values") or [])
        error = out.get("error") or f"{got} values for {len(sub)} rows"
        self.log("error", tool="script", error=error[:500], harness=False)
        values = [math.nan] * len(frame)
    return frame.assign(
        **{hyp.column: pd.Series(values, index=frame.index, dtype=float)}
    )


class AgentTeam(Method):
    """LLM agents with tools, a critic and the checker.

    Args:
        cfg: ``methods.toml`` plus ``agents`` (``agents.toml``; loaded if absent).
    """

    name = "agents"
    runtime = ("llm", "llms", "agents", "sandbox", "ranker", "kept", "calling", "past")
    runtime += ("kept_key",)  # set on a resume: never carried on

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg, self.acfg = cfg, cfg.get("agents") or load("agents")
        team = self.acfg["team"]
        self.on = set(team["features"])
        self.checker = Checker(cfg["checker"])
        self.rule = ThresholdRule(cfg["threshold"], cfg["checker"]["start_alpha"])
        spc = cfg["spc"]
        if "watch_2sigma" in self.on:
            spc = spc | {"start_alpha": team["watch_start_alpha"]}
        self.watch = SPC(cfg | {"spc": spc})
        self.watch.name = "agents.watch"
        self.tables, self.budgets = ReleasedTables(), Budgets(self.acfg["budgets"])
        self.monitors = Monitors(self.acfg["monitors"])
        self.library, self.cases = ToolLibrary(None), CaseMemory(None)
        self.now_h, self.next_sweep_h, self.role = 0.0, team["sweep_every_h"], ""
        self.findings, self.new_claims, self.metrology = [], [], []
        self.verdicts: list[dict[str, Any]] = []
        self.call_no, self.call_extra = 0, {}
        self.ranker: Any = None
        self.build()
        self.talks = (
            carried(self.agents, self.acfg) if "carried_context" in self.on else {}
        )

    def build(self) -> None:
        """The runtime parts: the model, the agents and (lazily) the sandbox."""
        team, roles = self.acfg["team"], self.acfg["roles"]
        self.llm, self.llms = _build_llms(self.acfg, "llm_cache" in self.on)
        self.agents = [
            Agent(r, _tools(roles[r], self.on), self.llms.get(r, self.llm))
            for r in team["roles"]
        ]
        self.sandbox = self.kept = self.past = None  # built when restored
        self.kept_key = ""  # the per-call seeds' key, if not this arm's own (a resume)
        self.calling: dict[str, Any] = {}  # the tool call under way (agent.py)

    def set_ranker(self, ranker: Any) -> None:
        """Attach the arm's ranker so ``world_model`` and briefs share its fits."""
        self.ranker = ranker
        if hasattr(ranker, "share_tables"):
            ranker.share_tables(self.tables)

    def bind(self, ctx: RunContext) -> None:
        super().bind(ctx)
        for llm in {self.llm, *self.llms.values()}:
            llm.bind(ctx)
        self.watch.bind(ctx)
        team, folder = self.acfg["team"], ctx.folder
        if folder is not None and "tool_library" in self.on:
            self.library = ToolLibrary(ctx.store("library"), team["library_from"])
        if folder is not None and "case_memory" in self.on:
            self.cases = CaseMemory(ctx.store("cases"), team["cases_from"])
        if folder is not None and (Path(folder) / "kept" / INDEX).exists():  # resumed
            self.kept = Kept(ctx.store("kept"), self.kept_key or key(ctx.seed, folder))
        if folder is not None and "past_work" in self.on:  # after a restore
            past = team["past_from"]
            self.past = PastWork(ctx.store("past"), past, self.checker, self.now_h)

    def load(self, state: dict[str, Any]) -> None:
        acfg, ranker = self.acfg, self.ranker
        super().load(state)
        self.acfg, self.ranker = acfg, ranker
        self.on = set(acfg["team"]["features"])
        self.budgets.cfg = acfg["budgets"]
        due = self.now_h + acfg["team"]["sweep_every_h"]  # a slower save's
        self.next_sweep_h = min(self.next_sweep_h, due)
        self.build()
        _refresh_talks(self)
        if ranker is not None and hasattr(ranker, "share_tables"):
            ranker.share_tables(self.tables)

    def close(self) -> None:
        """Stop the sandbox server and close any persistent LLM streams."""
        if self.sandbox is not None:
            self.sandbox.close()
        for llm in {self.llm, *self.llms.values()}:
            llm.close()

    def step(self, now_h: float, rows: list[Row]) -> Decision:
        self.now_h = now_h
        self.tables.add(rows)
        self.watch.step(now_h, rows)
        trips = [
            {
                "entity_id": c,
                "view": "depth"
                if v == "depth_resid"
                else ("trace_stats" if "etch_" in v else "sensor"),
                "column": v,
                "z": round(z, 2),
            }
            for t, c, z, v in self.watch.alarms
            if math.isclose(t, now_h)
        ]
        maint = [r for r in rows if r.source == "maintenance"]
        for row in sorted(maint, key=lambda r: r.values["kind"] == "repair"):
            if row.values["kind"] in ("engineer_verdict", "repair"):
                learn(self, row)
        if self.checker.claims and self.rule.next_h is None:
            self.rule.begin(now_h)  # from the first claim, as the fixed script's
            self.rule.in_period = 0  # not the verdicts counted while it never ran
        alpha = self.rule.update(now_h, rows, self.log)
        self.checker.evaluate(self.tables, now_h, alpha, self.log, self.derive)
        if "monitors" in self.on:
            trips += monitor_trips(self, now_h)
        why = "sweep" if now_h >= self.next_sweep_h else ""
        if not why and trips:
            why = "trip" if self.budgets.trigger(now_h) else ""
            if not why:
                self.log("budget", role="", refused="trigger wakes per week")
        think_s = self._wake(why, trips) if why else 0.0
        if why == "sweep":
            self.next_sweep_h = now_h + self.acfg["team"]["sweep_every_h"]
        requests, self.metrology = self._leads() + self.metrology, []
        return Decision(requests, think_s if "think_time" in self.on else 0.0)

    def _wake(self, why: str, trips: list[dict[str, Any]]) -> float:
        """Run every role once; return the thinking time, s."""
        team = self.acfg["team"]
        self.budgets.start(self.now_h)
        self.findings, self.new_claims, self.gpu_s, notes, think = [], [], 0.0, {}, 0.0
        library = [LibraryTool(e) for e in self.library.top(team["library_shown"])]
        live, open_ = _wake_input(self, why, trips)
        shown = [c for c in self.checker.claims.values() if c.status in LIVE][-10:]
        evidence = [brief(c, self.checker, self.now_h) for c in shown]  # the critic's
        try:
            for agent in self.agents:
                seen = live
                if any(t.name == "review" for t in agent.tools):
                    notes["pending"] = [
                        brief(c, self.checker, self.now_h) for c in self.new_claims
                    ]
                    seen = live | {"claims": evidence}
                text, seconds = agent.run(self, seen | notes, library)
                think += seconds
                notes[f"{agent.role}_said"] = text[:1500]
                notes["findings"] = sorted(self.findings, key=lambda f: -abs(f["z"]))[
                    :10
                ]
        except InfrastructureError:
            raise
        except Exception as error:
            self.log(
                "error",
                tool="",
                error=f"{type(error).__name__}: {error}"[:500],
                harness=True,
            )
        accepted = sum(c.status == "accepted" for c in self.checker.claims.values())
        summary = " | ".join(
            f"{k}: {v}" for k, v in notes.items() if k.endswith("_said")
        )
        self.log(
            "wake",
            why=why,
            trips=[t.get("monitor_id") or t["entity_id"] for t in trips],
            open_claims=len(open_),
            accepted=accepted,
            findings=summary[:2000],
        )
        return think + self.gpu_s  # GPU fits: their configured time each

    def _leads(self) -> list[Request]:
        best: dict[str, Request] = {}
        for c in self.checker.accepted(self.now_h, self.acfg["team"]["lead_ttl_h"]):
            h = c.hyp
            if h.entity_id not in best:
                why = {"claim_id": c.claim_id, "column": h.column, "e_value": c.e_value}
                if h.by.startswith("monitor:"):
                    why["monitor_id"] = int(h.by.split(":")[1])
                why |= {"model": True} if h.state else {}  # a model claim's lead
                best[h.entity_id] = Request(
                    "inspect", h.entity_type, h.entity_id, c.p_real, evidence=why
                )
        return list(best.values())

    run_code = _run_code  # the jail's calls, kept (module functions: the
    log = _log  # class stays under 200 lines)
    derive = _derive
