"""Past work the agents look up and reuse.

``past/past.jsonl`` is append-only and carried like the tool library: a continued run
copies the earlier block's file whole, then adds its own block's work as it happens. A
run continuing one that has no such file first imports the earlier blocks, following
``continue_from`` links only and reading only this arm's own transcripts and events.
Every line is the system's record of what the arm did and was told: the checker's
claims and decisions, the jail's code runs and the engineer's verdicts.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ai_semi.agents.memory import _Store, used
from ai_semi.config import find
from ai_semi.interfaces import Tool

if TYPE_CHECKING:
    from ai_semi.agents.team import AgentTeam
    from ai_semi.methods.checker import Checker, Claim

NAME = "past.jsonl"
KINDS = ("model", "claim", "code", "inspection")
HYP = ("entity_type", "entity_id", "view", "column", "direction", "since_h")
SHOWN = 8  # entries per look-up: a tool result is cut to max_result_chars
OUT_CHARS = 300  # a code run's output summary
NOT_KEPT = "ran before task 048: inputs and fitted states were not recorded"
TRACEBACK = "Traceback (most recent call last):"
UNREAD = "the error could not be read from the record"  # never a line of the stdout
ENDS = {"accept": "accepted", "reject": "expired"}  # the checker's decisions


def sha(state: str) -> str:
    """A fitted state's sha256 (of its pickle, as the kept record holds it)."""
    return hashlib.sha256(base64.b64decode(state)).hexdigest()


def code_line(code: str, error: str | None, stdout: str) -> dict[str, Any]:
    """A code run's code, whether it ran, and a short summary of its output."""
    lines = (error or "").strip().splitlines()
    out = lines[-1] if lines else stdout[:OUT_CHARS]
    return {"code": code, "ok": not error, "out": out}


def claim_line(
    claim: Claim, block: int, fit: dict | None = None, reuse: dict | None = None
) -> dict[str, Any]:
    """A claim, and its model if it has a fitted state."""
    h = claim.hyp
    line = {"kind": "claim", "id": f"claim {claim.claim_id}", "block": block}
    line |= {"t_h": claim.registered_h, "role": h.by, "claim_id": claim.claim_id}
    line |= {k: getattr(h, k) for k in HYP} | {"code": h.script, "model": None}
    if h.state:
        model = fit or {"fit_h": None, "fit_call": None, "tables": None}
        line["model"] = {"state": sha(h.state), "reused": reuse} | model
    return line


def outcome(claim_id: int, way: str, t_h: float, e_value: float | None) -> dict:
    """How a claim ended (or was accepted), and its e-value then."""
    line = {"kind": "outcome", "of": f"claim {claim_id}", "t_h": t_h, "outcome": way}
    return line | ({"e_value": e_value} if e_value is not None else {})


class PastWork(_Store):
    """The chain's work so far, as the agents look it up.

    Args:
        folder: This arm's ``past`` store folder (None: memory only).
        start_from: The earlier block's ``past`` folder, or "none".
        checker: This run's checker, restored (an import reads its claims).
        now_h: Where this block starts, h.
    """

    def __init__(
        self,
        folder: Path | None,
        start_from: str | None,
        checker: Checker,
        now_h: float,
    ) -> None:
        earlier = Path(start_from) if start_from and start_from != "none" else None
        kept = earlier if earlier is not None and earlier.is_dir() else None
        super().__init__(folder, NAME, str(kept) if kept else None)
        if earlier is not None and kept is None:  # its blocks kept no past work
            for record in import_chain(earlier.parent, checker):
                self.append(record)
        blocks = [r["block"] for r in self.records if r["kind"] == "block"]
        self.block = max(blocks, default=0) + (not self.resumed)  # resumed: the same
        self.counts = used(self.records, self.block, ("code", "inspection"))
        job = Path(folder).parents[1].name if folder else ""  # runs/<job>/<arm>/past
        start = {"kind": "block", "block": self.block, "job": job, "from_h": now_h}
        if not self.resumed:  # a resumed block is under way
            self.append(start)

    def _id(self, kind: str) -> str:
        self.counts[kind] += 1
        return f"{kind} {self.block}.{self.counts[kind]}"

    def code(self, team: AgentTeam, out: dict[str, Any]) -> None:
        """A run_python call (its own code, not a reused model's)."""
        args, kept = team.calling.get("args", {}), team.kept
        line = {"kind": "code", "id": self._id("code"), "block": self.block}
        line |= {"t_h": team.now_h, "role": team.role}
        line |= code_line(
            str(args.get("code", "")), out.get("error"), out.get("stdout") or ""
        )
        call = f"{kept.n:06d}" if kept is not None and kept.n else None
        self.append(line | {"call": call, "model": team.calling.get("reuse")})

    def note(self, team: AgentTeam, kind: str, data: dict[str, Any]) -> None:
        """A claim (with its model), a checker decision or a critic's rejection."""
        claim = team.checker.claims.get(data.get("claim_id"))
        if claim is None:
            return
        if kind == "claim" and not data.get("carried"):
            fit = self._fit(team, claim)
            self.append(claim_line(claim, self.block, fit, team.calling.get("reuse")))
        elif kind == "check" and data.get("decision") in ENDS:
            way = ENDS[data["decision"]]
            self.append(outcome(claim.claim_id, way, team.now_h, data.get("e_value")))
        elif kind == "review" and data.get("decision") == "reject":
            self.append(outcome(claim.claim_id, "rejected", team.now_h, None))

    def _fit(self, team: AgentTeam, claim: Claim) -> dict | None:
        """The fit call behind a claim's state: this tool call's, else the first kept
        model with the same state (a monitor's copy, or a model reused as is)."""
        kept, h = team.kept, claim.hyp
        calls = kept.in_tool.get(team.calling.get("tool_call"), []) if kept else []
        fits = [kept.fits[c] for c in calls if c in kept.fits]
        if fits or not h.state:
            return fits[-1] if fits else None
        models = (e["model"] for e in self.entries().values() if e["kind"] == "claim")
        same = next((m for m in models if m and m["state"] == sha(h.state)), None)
        return same and {k: same[k] for k in ("fit_h", "fit_call", "tables")}

    def verdict(self, values: dict, now_h: float, behind: list, ended: list) -> None:
        """An engineer's verdict, with the accepted claims behind it, and the open
        claims it (or a repair) closed."""
        if values["kind"] == "engineer_verdict":
            line = {"kind": "inspection", "id": self._id("inspection")}
            line |= {
                "block": self.block,
                "t_h": now_h,
                "entity_id": values["chamber_id"],
            }
            line |= {
                "verdict": values["verdict"],
                "request_id": values.get("request_id"),
            }
            self.append(line | {"claims": [f"claim {c.claim_id}" for c in behind]})
        for c in ended:
            if c not in behind:
                self.append(outcome(c.claim_id, "closed", now_h, None))

    def entries(self) -> dict[str, dict[str, Any]]:
        """Entries by id, with their claims' outcomes and verdicts folded in."""
        out: dict[str, dict[str, Any]] = {}
        for r in self.records:
            if r["kind"] in ("claim", "code", "inspection"):
                start = {"claim": "open", "code": "ok" if r.get("ok") else "error"}
                out[r["id"]] = dict(r, outcome=start.get(r["kind"], r.get("verdict")))
            elif r["kind"] == "outcome" and r["of"] in out:
                out[r["of"]] |= {"outcome": r["outcome"], "decided_h": r["t_h"]}
                out[r["of"]] |= {"e_value": r["e_value"]} if "e_value" in r else {}
            if r["kind"] == "inspection":
                for of in (o for o in r["claims"] if o in out):
                    out[of]["verdict"] = r["verdict"]
        return out

    def look(self, args: dict[str, Any], checker: Checker, max_chars: int) -> str:
        """The look-up tool: matching entries, newest first, or one entry in full
        (``max_chars``: a tool result's cut, characters)."""
        entries = self.entries()
        if args.get("id"):
            entry = entries.get(str(args["id"]).strip())
            if entry is None:
                raise ValueError(
                    f"no entry {args['id']!r}; ids look like {list(entries)[-3:]}"
                )
            return _show(entry, checker, max_chars)
        kind = str(args.get("kind") or "")
        if kind and kind not in KINDS:
            raise ValueError(f"kind {kind!r} not in {KINDS}")
        want = {k: str(args[k]) for k in ("entity_type", "view", "column", "outcome")
                if args.get(k) not in (None, "")}  # fmt: skip
        block = int(args["block"]) if args.get("block") not in (None, "") else None
        pick = "claim" if kind == "model" else kind  # a code run's model: a reuse note
        hits = [
            e
            for e in entries.values()
            if (not pick or e["kind"] == pick)
            and (kind != "model" or e["model"])
            and all(str(e.get(k)) == v for k, v in want.items())
            and block in (None, e["block"])
        ]
        head = f"{len(hits)} of {len(entries)} entries match; newest first:"
        return "\n".join([head, *(_summary(e) for e in hits[::-1][:SHOWN])])


def _summary(e: dict[str, Any]) -> str:
    """One entry as one line."""
    where = f"{e['id']} (block {e['block']}, {e['t_h']:.0f} h"
    if e["kind"] == "code":
        return f"{where}, {e['role']}): {e['outcome']}: {e['out'][:80]!r}"
    if e["kind"] == "inspection":
        return f"{where}): {e['entity_id']} {e['verdict']}; claims {e['claims']}"
    way = "up" if e["direction"] > 0 else "down"
    what = f"{e['entity_type']} {e['entity_id']} {e['view']}.{e['column']} {way}"
    tag = ", model" if e.get("model") else ""
    end = f"; verdict {e['verdict']}" if e.get("verdict") else ""
    what += f" since {e['since_h']:.0f} h: {e['outcome']}{end}"
    return f"{where}, {e['role']}{tag}): {what}"


def _show(e: dict[str, Any], checker: Checker, max_chars: int) -> str:
    """One entry's code, then its record (a claim's windows from the checker). Code
    longer than the result's cut (``max_chars``) is shortened, saying by how much."""
    code, room = e.get("code") or "(none)", max_chars - len("code:\n\n")
    if len(code) > room:
        note = "\n({} characters of code left out)"
        keep = max(0, room - len(note.format(len(code))))
        code = code[:keep] + note.format(len(code) - keep)
    record = {k: v for k, v in e.items() if k != "code"}
    claim = checker.claims.get(e.get("claim_id"))
    if claim is not None:
        record["windows"] = [
            {"from_h": round(w["window_start_h"]), "z": w["z"] and round(w["z"], 2)}
            | {"e": round(w["e"], 2)}
            for w in claim.windows
        ]
    return f"code:\n{code}\nrecord: {json.dumps(record, default=str)}"


def reuse(team: AgentTeam, args: dict[str, Any]) -> dict[str, Any]:
    """The past model a claim or run_python call names (``model``, a claim id): its
    code, and its fitted state unless ``refit``. The system, not the agent, decides it
    is reused as is: the code and state are the stored ones, and no fit runs."""
    number = re.sub(r"\D", "", str(args["model"]))
    entries = team.past.entries() if team.past is not None else {}
    entry = entries.get(f"claim {number}", {})
    claim = team.checker.claims.get(int(number)) if number else None
    model = entry.get("model")
    if (
        not model
        or claim is None
        or not claim.hyp.state
        or sha(claim.hyp.state) != model["state"]
    ):
        models = [i for i, e in entries.items() if e["kind"] == "claim" and e["model"]]
        raise ValueError(
            f"model {args['model']!r} is not a kept model; models: {models[-SHOWN:]}"
        )
    how = "refit" if str(args.get("refit", "")).lower() in ("true", "1") else "loaded"
    team.calling["reuse"] = {"model": entry["id"], "as": how}
    loaded = how == "loaded"
    state, fit_h = (claim.hyp.state, model["fit_h"]) if loaded else ("", None)
    return {"code": claim.hyp.script, "state": state, "fit_h": fit_h}


def with_model(code: str, got: dict[str, Any]) -> str:
    """run_python's code after a past model's: ``state`` is its fitted state (or, for a
    refit, ``fit(tables)`` on today's data)."""
    start = "saved_state()" if got["state"] else "fit(tables)"
    return f"{got['code']}\nstate = {start}\n{code}"


class PastTool(Tool):
    name = "past"
    feature = "past_work"  # offered only with this feature (team._tools)
    description = (
        "All blocks' models, claims, code, inspections; id shows one. "
        "model=<claim id> in claim or run_python reuses its fitted model; "
        "refit=true retrains."
    )
    params = {"kind": "string", "entity_type": "string", "view": "string"}
    params |= {"column": "string", "outcome": "string", "block": "integer"}
    params |= {"id": "string"}

    def call(self, args: dict[str, Any], ctx: AgentTeam) -> str:
        if ctx.past is None:
            raise ValueError("no past store in this run")
        return ctx.past.look(args, ctx.checker, ctx.acfg["team"]["max_result_chars"])


def chain(arm: Path) -> list[Path]:
    """An arm's folder and those of the runs it continues, oldest first."""
    out = [arm]
    while True:
        recorded = json.loads((out[-1].parent / "provenance.json").read_text())
        earlier = recorded["config"]["run"]["job"].get("continue_from")
        if not earlier:
            return out[::-1]
        out.append(find(f"runs/{earlier}", out[-1].parents[2]) / arm.name)


def import_chain(arm: Path, checker: Checker) -> Iterator[dict[str, Any]]:
    """Blocks 1..n of the chain ending at ``arm``: claims (the restored checker's),
    their decisions and verdicts (the arm's events), run_python (its transcript)."""
    status: dict[int, str] = {}  # claims carry across blocks
    for block, folder in enumerate(chain(arm), start=1):
        yield {
            "kind": "block",
            "block": block,
            "job": folder.parent.name,
            "from_h": None,
        }
        lines = [*_codes(folder / "transcript.jsonl", block)]
        lines += _events(
            folder.parent / "events.jsonl", folder.name, block, checker, status
        )
        yield from sorted(lines, key=lambda r: r["t_h"])


def _codes(path: Path, block: int) -> Iterator[dict[str, Any]]:
    """run_python calls in a transcript, each with the result its agent read."""
    pending: dict[str, list[dict]] = {}
    n = 0
    for text in path.read_text().splitlines() if path.exists() else []:
        r = json.loads(text)
        m = r.get("message") or {}
        if m.get("role") == "assistant":
            calls = [c["function"] for c in m.get("tool_calls") or []]
            pending.setdefault(r["role"], []).extend(calls)
        elif m.get("role") == "tool" and pending.get(r["role"]):
            call = pending[r["role"]].pop(0)
            if call["name"] != "run_python" or m.get("tool_name") not in (
                None,
                "run_python",
            ):
                continue
            args = call["arguments"]
            args = json.loads(args) if isinstance(args, str) else args
            got = m.get("content") or ""
            n += 1
            line = {"kind": "code", "id": f"code {block}.{n}", "block": block}
            line |= {"t_h": r["t_h"], "role": r["role"]}
            error = _error_line(got) if got.startswith("error:") else None
            line |= code_line(str(args.get("code", "")), error, got)
            yield line | {"call": None, "model": None, "kept": NOT_KEPT}


def _error_line(got: str) -> str:
    """An old run_python error's exception line. Its result ran the traceback and the
    stdout together ("error: RuntimeError: <traceback><stdout>"): the line after the
    last traceback's frames, never a line of the stdout."""
    lines = got.removeprefix("error: ").removeprefix("RuntimeError: ").splitlines()
    if TRACEBACK not in lines:
        return lines[0] if len(lines) == 1 else UNREAD
    after = lines[len(lines) - lines[::-1].index(TRACEBACK) :]
    return next((x for x in after if x and not x[0].isspace()), UNREAD)


def _events(
    path: Path, arm: str, block: int, checker: Checker, status: dict[int, str]
) -> list[dict[str, Any]]:
    """Claims, decisions and verdicts from a block's events, this arm's only (the
    other arms' verdicts are facts these agents never had)."""
    out, n = [], 0
    for text in path.read_text().splitlines() if path.exists() else []:
        e = json.loads(text)
        if e.get("arm") != arm:
            continue
        kind, d, t_h = e["kind"], e["data"], e["t_h"]
        claim = checker.claims.get(d.get("claim_id"))
        if kind == "claim" and claim is not None and not d.get("carried"):
            status[claim.claim_id] = "open"
            fit = {"fit_h": claim.registered_h, "fit_call": None, "tables": None}
            out.append(claim_line(claim, block, fit) | {"kept": NOT_KEPT})
        elif kind == "check" and claim is not None and d.get("decision") in ENDS:
            status[claim.claim_id] = ENDS[d["decision"]]
            way = status[claim.claim_id]
            out.append(outcome(claim.claim_id, way, t_h, d.get("e_value")))
        elif kind == "review" and claim is not None and d.get("decision") == "reject":
            status[claim.claim_id] = "rejected"
            out.append(outcome(claim.claim_id, "rejected", t_h, None))
        elif kind == "verdict":
            on = [c for c, s in status.items() if s in ("open", "accepted")]
            on = [c for c in on if checker.claims[c].hyp.entity_id == d["entity_id"]]
            n += 1
            line = {
                "kind": "inspection",
                "id": f"inspection {block}.{n}",
                "block": block,
            }
            line |= {"t_h": t_h, "entity_id": d["entity_id"], "verdict": d["verdict"]}
            line |= {"request_id": d.get("request_id")}
            out.append(
                line | {"claims": [f"claim {c}" for c in on if status[c] == "accepted"]}
            )
            out += [outcome(c, "closed", t_h, None) for c in on if status[c] == "open"]
            status.update({c: "closed" for c in on})
    return out
