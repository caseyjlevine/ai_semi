"""The agents' tools. Each takes JSON arguments and the team, and returns text.

Agent output is untrusted: every argument is checked here, and the team wraps every
call in a guard that logs the error and carries on.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ai_semi.agents.kept import FIT
from ai_semi.agents.past import reuse, with_model
from ai_semi.agents.sandbox import VIEWS, claim_trial
from ai_semi.interfaces import Tool
from ai_semi.methods.checker import LIVE, Hypothesis
from ai_semi.methods.helpers import check_claim_baseline, compare, pick_wafers
from ai_semi.types import Request

if TYPE_CHECKING:
    from ai_semi.agents.team import AgentTeam

ENTITY_COLUMN = {
    "etch_chamber": "chamber_id",
    "dep_tool": "tool_id",
    "scanner": "scanner_id",
    "metrology_tool": "metrology_tool_id",
}
DEP_VIEWS = ("dep", "film")  # elsewhere tool_id names an etch (or any) tool
MAX_SERIES = 120  # points in a tool_call series (explorer contract)
SHOWN = 8  # entities listed in a compare result
DECISIONS = ("keep", "reject")
LAG_OPS = (".diff(", ".shift(", ".rolling(", ".ewm(", ".pct_change(")


def _view(args: dict[str, Any]) -> tuple[str, str, str, str]:
    """Checked view, column, entity type and entity column."""
    view, column = str(args.get("view", "")), str(args.get("column", ""))
    entity_type = str(args.get("entity_type", "etch_chamber"))
    if view not in VIEWS:
        raise ValueError(f"view {view!r} not in {VIEWS}")
    if entity_type not in ENTITY_COLUMN:
        raise ValueError(f"entity_type {entity_type!r} not in {tuple(ENTITY_COLUMN)}")
    return view, column, entity_type, ENTITY_COLUMN[entity_type]


def _number(args: dict[str, Any], key: str, default: float, kind: type = float) -> Any:
    """A numeric argument, or a ValueError naming it and the type it must be."""
    value = args.get(key, default)
    try:
        return kind(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{key} must be {kind.__name__}, not {value!r}") from None


def _entity(
    frame: pd.DataFrame, view: str, entity_type: str, entity_id: str | None = None
) -> None:
    """Raise unless the view names entities of this type (and this one, if given)."""
    if frame.empty:
        return
    types = [
        k
        for k, col in ENTITY_COLUMN.items()
        if col in frame and (k != "dep_tool" or view in DEP_VIEWS)
    ]
    if entity_type not in types:
        raise ValueError(f"view {view!r} has entity types {types}, not {entity_type!r}")
    ids = frame[ENTITY_COLUMN[entity_type]].astype(str)
    if entity_id is not None and not (ids == entity_id).any():
        raise ValueError(f"no entity {entity_id!r} in {view}: {sorted(set(ids))[:20]}")


def findings(
    team: AgentTeam, args: dict[str, Any], code: str = "", script: str = ""
) -> str:
    """Run :func:`compare` for every entity of a type; note the findings for the
    team; return the strongest as text (and a series of the top one)."""
    view, column, entity_type, entity_col = _view(args)
    # the screens' window, as the script's (the checker's is per view)
    window = _number(args, "window_h", team.cfg["fixed_script"]["window_h"])
    hyp = Hypothesis(
        view, column, entity_type, entity_col, "", 1, team.now_h, script=code
    )
    frame = team.checker.frame(hyp, team.tables, team.derive)
    _entity(frame, view, entity_type)
    if column not in frame:
        return f"no column {column!r} in {view}; columns: {list(frame.columns)[:20]}"
    since = team.now_h - window
    result = compare(frame, entity_col, column, since, team.now_h)
    result = result[result["z"].notna()].sort_values("z", key=abs, ascending=False)
    for entity, r in result.iterrows():
        z_val, chg = round(float(r["z"]), 2), float(r["change"])
        team.findings.append({
            "view": view, "column": column, "entity_type": entity_type,
            "entity_col": entity_col, "entity_id": str(entity), "since_h": since,
            "z": z_val, "change": chg, "script": script,
        })  # fmt: skip
    if result.empty:
        return f"no entity has {team.cfg['checker']['min_n']}+ rows on both sides"
    top = str(result.index[0])
    rows = frame[frame[entity_col].astype(str) == top]
    points = rows[["known_at_h", column]].dropna().to_numpy(float)
    step = max(1, math.ceil(len(points) / MAX_SERIES))
    series = [[round(t, 2), round(v, 6)] for t, v in points[::step][:MAX_SERIES]]
    team.call_extra = {"entity_id": top, "series": {"label": column, "points": series}}
    team.call_extra["z"] = float(result["z"].iloc[0])  # the strongest: the grade
    return result.head(SHOWN).round(3).to_string()


class RunPython(Tool):
    name = "run_python"
    description = (
        "Run Python on released data (`tables`, compare, pd, np); prints return."
    )
    with_models = (
        " Also torch, sklearn, decode_wafer_map(hex) -> 32x32 map, "
        "load_traces(uids) -> (N,100,5) 1 Hz traces (TRACE_SENSORS, TRACE_STEPS)."
    )
    with_gpu = " CPU only, 60 s; claim fits get the GPU."
    params = {"code": "string", "model": "integer", "refit": "boolean"}

    def call(self, args: dict[str, Any], ctx: AgentTeam) -> str:
        code, got = str(args.get("code", "")), None
        if args.get("model") not in (None, ""):  # a past model's code first
            got = reuse(ctx, args)
            code = with_model(code, got)
        out = ctx.run_code(code, state=got["state"] if got else "")
        if out.get("error"):  # the guard logs it and grades the call "error"
            raise RuntimeError(out["error"] + (out.get("stdout") or ""))
        return out.get("stdout") or "(no output)"


class Compare(Tool):
    name = "compare"
    description = (
        "z of each entity's change in a column over window_h against its earlier "
        "level, less the fleet's."
    )
    params = {
        "view": "string", "column": "string",
        "entity_type": "string", "window_h": "number",
    }  # fmt: skip

    def call(self, args: dict[str, Any], ctx: AgentTeam) -> str:
        return findings(ctx, args)


class Claim(Tool):
    name = "claim"
    description = (
        "Claim a view column (sensor, trace_stats, trace, depth, defect, dep, "
        "film, adi_cd) moved (1 or -1) on entity_id since since_h; code may "
        "define value(frame)."
    )
    with_models = (
        " Or fit(tables) trains a torch/sklearn model for value(frame, state) "
        "(e.g. LSTM/GRU/Conv1d on load_traces for view='trace')."
    )
    with_gpu = " fit: CUDA GPU, 15 min; value: CPU, 60 s."
    params = {
        "view": "string", "column": "string", "entity_type": "string",
        "entity_id": "string", "direction": "integer", "since_h": "number",
        "code": "string", "script": "string", "model": "integer", "refit": "boolean",
    }  # fmt: skip

    def call(self, args: dict[str, Any], ctx: AgentTeam) -> str:
        view, column, entity_type, entity_col = _view(args)
        entity_id, frame = str(args.get("entity_id", "")), ctx.tables.view(view)
        _entity(frame, view, entity_type, entity_id)
        direction = _number(args, "direction", 0, int)
        since = _number(args, "since_h", math.nan)
        script, raw_code = str(args.get("script") or ""), str(args.get("code") or "")
        wanted = args.get("model") not in (None, "")
        if wanted and (raw_code or script):
            raise ValueError("pass model or code (or script), not both")
        got = reuse(ctx, args) if wanted else None
        names = sorted(e["name"] for e in ctx.library.entries().values())
        if raw_code and script in ("value", "compare", "run_python"):
            script = script if script in names else ""
        if script and script not in names:
            raise ValueError(f"script {script!r} is not a library tool: {names}")
        code = got["code"] if got else raw_code or ctx.library.code(script)
        if direction not in (1, -1) or not math.isfinite(since) or since >= ctx.now_h:
            raise ValueError(
                f"direction {direction} must be 1 or -1, since_h {since} before now"
            )
        if code and any(op in code for op in LAG_OPS) and "groupby" not in code:
            raise ValueError(
                f"code uses lag/rolling across mixed entities without "
                f"groupby({entity_col!r}); must group by {entity_col!r} or "
                f"pass code='' to test {column!r} directly"
            )
        fit = "model_claims" in ctx.on and not (got and got["state"])
        state = got["state"] if got else ""
        trial, fit_cut, vals = claim_trial(
            ctx, view, frame, since, code, fit, state, bool(FIT.search(code))
        )
        check_claim_baseline(
            frame, entity_col, entity_id, column, since,
            ctx.now_h, ctx.cfg["checker"], vals,
        )  # fmt: skip
        if code and not ctx.budgets.script():
            return "refused: no scripts left in this run's budget"
        hyp = Hypothesis(
            view, column, entity_type, entity_col, entity_id, direction, since,
            by=ctx.role, script=code,
            fitted_h=fit_cut if trial.get("state") else (got and got["fit_h"]),
            **Hypothesis.fitted(trial, state),
        )  # fmt: skip
        claim = ctx.checker.register(hyp, ctx.tables, ctx.now_h, ctx.log, ctx.derive)
        if claim is None:
            return "already claimed (open or accepted)"
        ctx.new_claims.append(claim)
        said = f"claim {claim.claim_id} committed; the checker tests it on later lots"
        return " ".join([said, *([trial["note"]] if trial.get("note") else [])])


class Review(Tool):
    name = "review"
    description = (
        "Keep or reject a pending claim (decision keep or reject) with a short reason."
    )
    params = {"claim_id": "integer", "decision": "string", "reason": "string"}

    def call(self, args: dict[str, Any], ctx: AgentTeam) -> str:
        claim = ctx.checker.claims.get(_number(args, "claim_id", -1, int))
        decision = str(args.get("decision", ""))
        if claim is None or claim.status not in LIVE or decision not in DECISIONS:
            live = [c.claim_id for c in ctx.checker.claims.values() if c.status in LIVE]
            raise ValueError(
                f"review takes a listed claim_id (open or accepted: {live}) and "
                f"decision keep or reject, not {args.get('claim_id')} and {decision!r}"
            )
        if decision == "reject":
            claim.status, claim.decided_h = "rejected", ctx.now_h
        reason = str(args.get("reason", ""))[:300]
        ctx.log("review", claim_id=claim.claim_id, decision=decision, reason=reason)
        return f"claim {claim.claim_id}: {decision}"


class RequestMetrology(Tool):
    name = "request_metrology"
    description = (
        "Depth readings of k recent wafers of an etch chamber "
        "(entity_id 'auto': highest WM2 uncertainty)."
    )
    params = {"entity_id": "string", "k": "integer"}

    def call(self, args: dict[str, Any], ctx: AgentTeam) -> str:
        raw = args.get("entity_id", "")
        raw = "" if raw is None else raw
        if not isinstance(raw, str):
            raise ValueError(
                f"entity_id must be a chamber_id string or 'auto', not {raw!r}"
            )
        sensor, chamber = ctx.tables.table("sensor"), raw.strip()
        k = int(np.clip(_number(args, "k", 3, int), 1, 10))
        if sensor.empty:
            return "no sensor rows yet"
        if chamber in ("", "auto"):
            if ctx.ranker is not None and hasattr(ctx.ranker, "pick_metrology_chamber"):
                chamber = ctx.ranker.pick_metrology_chamber(ctx.now_h, sensor)
            else:
                chamber = str(sensor.groupby("chamber_id").size().idxmax())
        recent = sensor[
            (sensor["chamber_id"] == chamber)
            & (sensor["known_at_h"] > ctx.now_h - 24.0)
        ]
        if ctx.ranker is not None and hasattr(ctx.ranker, "pick_metrology_wafers"):
            uids = ctx.ranker.pick_metrology_wafers(
                ctx.now_h, chamber, sensor, recent, k
            )
        else:
            uids = pick_wafers(sensor, ctx.tables.depth(), recent, k)
        uids = uids or recent["wafer_uid"].tail(k).tolist()
        if not uids:
            return f"no recent wafers on {chamber!r}"
        ctx.call_extra = {"entity_id": chamber}
        ctx.metrology.append(Request("metrology", "etch_chamber", chamber, uids=uids))
        return f"requested depth readings of {uids} (the fab's daily budget applies)"


class WorldModel(Tool):
    name = "world_model"
    description = (
        "WM2 counterfactual wafers saved (inspect, reroute, clean), spread, "
        "pending-lot fail risk, stage blame."
    )
    params = {"entity_id": "string", "entity_type": "string"}

    def call(self, args: dict[str, Any], ctx: AgentTeam) -> str:
        from ai_semi.wm2_ranker import infer_entity_type, known_entities

        raw_id, raw_type = args.get("entity_id"), args.get("entity_type", "")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError(f"entity_id must be a non-empty string, not {raw_id!r}")
        raw_type = "" if raw_type is None else raw_type
        if not isinstance(raw_type, str):
            raise ValueError(
                f"entity_type must be one of {tuple(ENTITY_COLUMN)}, not {raw_type!r}"
            )
        entity_id, entity_type = raw_id.strip(), raw_type.strip()
        if entity_type and entity_type not in ENTITY_COLUMN:
            raise ValueError(
                f"entity_type {entity_type!r} not in {tuple(ENTITY_COLUMN)}"
            )
        inferred = infer_entity_type(ctx.tables, entity_id)
        if ctx.tables.now_h() > 0.0 and not inferred:
            known = known_entities(ctx.tables)
            raise ValueError(f"entity_id {entity_id!r} must be one of {known[:20]}")
        kind = entity_type or inferred
        if entity_type and inferred and entity_type != inferred:
            raise ValueError(
                f"{entity_id!r} has type {inferred!r}, must match {[inferred]}"
            )
        ctx.call_extra = {"entity_id": entity_id}
        if ctx.ranker is None or not hasattr(ctx.ranker, "inspect_entity"):
            return "world model not fitted yet"
        info = ctx.ranker.inspect_entity(ctx.now_h, entity_id, kind)
        if not info.get("fitted"):
            return "world model not fitted yet"
        if not info.get("covered"):
            return f"entity={entity_id} ({kind}): not modelled by WM2"
        b_txt = ", ".join(f"{k}={v:.2f}" for k, v in info["blame"].items())
        top = f" ({info['top_lot']})" if info["top_lot"] else ""
        note = f" ({info['note']})" if info.get("note") else ""
        w_clean = info["wet_clean_saved"]
        return (
            f"entity={entity_id} ({kind}) fitted_at={info['fitted_at_h']:.1f}h\n"
            f"counterfactual_wafers_saved: inspect_repair={info['wafers_at_risk']:.1f} "
            f"(p_out_of_spec={info['out_of_spec_prob']:.2f}), "
            f"reroute_2h={info['reroute_2h_saved']:.1f}, "
            f"reroute_12h={info['reroute_12h_saved']:.1f}, "
            f"hold_2h={info['hold_saved']:.1f}, wet_clean={w_clean:.1f}\n"
            f"ensemble_spread: z_std={info['spread']:.3f}, "
            f"p_std={info['prob_spread']:.3f}\n"
            f"pending_lots_awaiting_sort: n={info['n_pending']}, "
            f"mean_p_fail={info['mean_p_fail']:.3f}, "
            f"max_p_fail={info['max_p_fail']:.3f}{top}\nblame: {b_txt}{note}"
        )


class SetThreshold(Tool):
    name = "set_threshold"
    description = (
        "Set the alarm alpha of the checker or watch charts (which), "
        "within bounds, with a reason."
    )
    params = {"which": "string", "alpha": "number", "reason": "string"}

    def call(self, args: dict[str, Any], ctx: AgentTeam) -> str:
        rules = {"checker": ctx.rule, "watch": ctx.watch.rule}
        rule = rules.get(str(args.get("which", "checker")))
        alpha = _number(args, "alpha", math.nan)
        if rule is None or not math.isfinite(alpha):
            raise ValueError(f"which must be one of {tuple(rules)}, alpha a number")
        before = rule.alpha
        rule.alpha = float(np.clip(alpha, rule.cfg["alpha_min"], rule.cfg["alpha_max"]))
        reason = str(args.get("reason", ""))[:300]
        ctx.log(
            "threshold", alpha_before=before, alpha_after=rule.alpha,
            wrong_in_window=rule.in_period, per_week=None, by="agents",
            reason=reason, which=args.get("which", "checker"),
        )  # fmt: skip
        return f"alpha {before:.3g} -> {rule.alpha:.3g}"


class LibraryTool(Tool):
    """A promoted script (or column) from the tool library, offered to every agent."""

    name = "library_tool"
    description = "A promoted script from the tool library."
    params = {"window_h": "number"}

    def __init__(self, entry: dict[str, Any]) -> None:
        self.entry, self.name = entry, entry["name"]
        self.description = entry["description"]

    def call(self, args: dict[str, Any], ctx: AgentTeam) -> str:
        e = self.entry
        ctx.library.use(e["key"], ctx.now_h)
        given = {
            "view": e["view"],
            "column": e["column"],
            "entity_type": e["entity_type"],
        }
        return findings(ctx, args | given, e["code"], e["name"])
