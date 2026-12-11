"""What the team learns from verdicts and monitors (functions of the team)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ai_semi.methods.checker import Checker, Claim, Hypothesis
from ai_semi.released import ReleasedTables
from ai_semi.types import Row

if TYPE_CHECKING:
    from ai_semi.agents.team import AgentTeam


def brief(
    claim: Claim, checker: Checker | None = None, now_h: float = 0.0
) -> dict[str, Any]:
    """A claim as one small JSON object for the agents' input. With ``checker`` (the
    critic's input): each checked window's hours, rows, z and evidence, the
    null's size and the hours left before the claim expires."""
    h = claim.hyp
    out = {"claim_id": claim.claim_id, "entity_id": h.entity_id, "view": h.view}
    out |= {"column": h.column, "direction": h.direction, "status": claim.status}
    out |= {"e_value": round(claim.e_value, 2)}
    if checker is None:
        return out
    windows = [
        {"from_h": w["window_start_h"], "to_h": w["window_end_h"], "n": w.get("n")}
        | {"z": None if w["z"] is None else round(w["z"], 2), "e": round(w["e"], 2)}
        for w in claim.windows
    ]
    left = round(checker.expires_h(claim) - now_h, 1)
    return out | {"null_n": len(claim.null), "windows": windows, "expires_in_h": left}


def wafers_on(tables: ReleasedTables, hyp: Hypothesis, now_h: float) -> int:
    """Released wafers etched on the entity from the claimed start to now."""
    sensor = tables.table("sensor")
    if sensor.empty or hyp.entity_col not in sensor:
        return 0
    on = sensor[hyp.entity_col].astype(str) == hyp.entity_id
    return int((on & sensor["known_at_h"].between(hyp.since_h, now_h)).sum())


def sisters(tables: ReleasedTables, chamber: str) -> list[str]:
    """Chambers on the same etch tool (from released sensor rows)."""
    sensor = tables.table("sensor")
    if sensor.empty:
        return []
    tools = set(sensor.loc[sensor["chamber_id"] == chamber, "tool_id"])
    return sorted(sensor.loc[sensor["tool_id"].isin(tools), "chamber_id"].unique())


def learn(team: AgentTeam, row: Row) -> None:
    """Cases, library promotions and monitors from a verdict; close the claims."""
    v, now = row.values, row.known_at_h
    entity, claims = v["chamber_id"], team.checker.claims.values()
    behind = [c for c in claims if c.hyp.entity_id == entity and c.status == "accepted"]
    if v["kind"] == "engineer_verdict":
        verdict = v["verdict"]
        team.verdicts.append({"entity_id": entity, "verdict": verdict, "t_h": now})
        for c in behind:
            if "case_memory" in team.on:
                lost = wafers_on(team.tables, c.hyp, now)
                team.cases.write(c, verdict, now, lost, team.log)
            if verdict == "repaired" and "tool_library" in team.on:
                way = "up" if c.hyp.direction > 0 else "down"
                words = f"{c.hyp.column} {way} ({c.hyp.view})"
                team.library.promote(c, words, now, team.log)
            if verdict == "repaired" and "monitors" in team.on:
                near = sisters(team.tables, entity)
                team.monitors.build(c, near, v.get("request_id"), team.log)
    ended = team.checker.close(entity, now)
    if team.past is not None:  # the inspection and the claims it ended
        team.past.verdict(v, now, behind, ended)


def monitor_trips(team: AgentTeam, now_h: float) -> list[dict[str, Any]]:
    """Monitor trips; each opens a claim on the tripped entity."""

    def frame_of(hyp: Hypothesis, tables: ReleasedTables):
        return team.checker.frame(hyp, tables, team.derive)

    trips = team.monitors.check(team.tables, now_h, frame_of, team.log)
    for trip in trips:
        b = team.monitors.items[trip["monitor_id"] - 1].hyp
        hyp = Hypothesis(
            b.view, b.column, b.entity_type, b.entity_col, trip["entity_id"],
            b.direction, trip["since_h"], by=f"monitor:{trip['monitor_id']}",
            script=b.script, state=b.state,
        )  # fmt: skip
        extra = {"monitor_id": trip["monitor_id"]}
        team.checker.register(hyp, team.tables, now_h, team.log, team.derive, **extra)
    return trips


def enrich_brief(
    team: AgentTeam, now_h: float, trips: list[dict[str, Any]], live: dict[str, Any]
) -> None:
    """Attach WM2 counterfactual and pending-lot summaries to a wake brief."""
    if team.ranker is None or not hasattr(team.ranker, "brief_summary"):
        return
    wm2 = team.ranker.brief_summary(now_h, trips[:5])
    if not wm2:
        return
    by_entity = wm2.pop("trips", {})
    live["trips"] = [
        dict(t)
        | (
            {"wm2": by_entity[t["entity_id"]]}
            if t.get("entity_id") in by_entity
            else {}
        )
        for t in live["trips"]
    ]
    if wm2:
        live["wm2"] = wm2
