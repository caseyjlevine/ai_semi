"""Scorer and money on a hand-built two-arm job (numbers worked by hand below)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from ai_semi.config import load
from ai_semi.scoring.money import inspection_usd
from ai_semi.scoring.score import by_week, score_job, window

SEGMENTS = [
    {
        "k": 0,
        "start_h": 0.0,
        "end_h": 100.0,
        "switch_h": 50.0,
        "seed": 1,
        "scenario": "single_bad_chamber",
    }
]


def fault(end_h: float, by: str) -> dict:
    return {
        "event_id": 0,
        "fault_type": "single_bad_chamber",
        "segment": 0,
        "plan_kind": "first",
        "onset_h": 10.0,
        "end_h": end_h,
        "repaired_by": by,
        "entity_type": "etch_chamber",
        "entity_id": "C1",
        "first_affected_h": 12.0,
        "first_sorted_h": 36.0,
        "params": {"size_nm": -1.5, "shift_nm": -1.73},
    }


def wafers() -> pd.DataFrame:
    times = [5.0, 11.0, 13.0, 20.0, 30.0, 40.0, 70.0]
    rows = [
        {
            "chamber": "C1",
            "etch_end_h": t,
            "lost_to_fault": t == 13.0,
            "event_ids": json.dumps([0] if 12 < t < 60 else []),
        }
        for t in times
    ]
    rows.append(
        {"chamber": "C2", "etch_end_h": 15.0, "lost_to_fault": False, "event_ids": "[]"}
    )
    return pd.DataFrame(rows).assign(
        dep_tool="D1", dep_end_h=0.0, scanner="S1", litho_end_h=0.0
    )


def ev(t_h: float, kind: str, /, **data) -> dict:
    return {
        "t_h": t_h,
        "arm": "spc",
        "source": "orchestrator",
        "kind": kind,
        "wall_utc": "",
        "data": data,
    }


def lead(t_h: float, entity: str | None) -> dict:
    ranked = (
        []
        if entity is None
        else [
            {
                "rank": 1,
                "entity_id": entity,
                "p_real": 0.9,
                "wafers_at_risk": 1.0,
                "hold": True,
                "claim_id": None,
            }
        ]
    )
    return ev(t_h, "leads", ranked=ranked)


SPC_EVENTS = [
    lead(25.0, "C2"),
    ev(
        25.0,
        "request",
        request_id=1,
        kind="inspect",
        entity_type="etch_chamber",
        entity_id="C2",
        hold=True,
    ),
    ev(25.0, "action", request_id=1, kind="hold", entity_id="C2", until_h=27.0),
    ev(27.0, "verdict", request_id=1, entity_id="C2", verdict="no_fault_found"),
    lead(31.0, "C1"),
    ev(
        31.0,
        "request",
        request_id=2,
        kind="inspect",
        entity_type="etch_chamber",
        entity_id="C1",
        hold=False,
    ),
    ev(35.0, "verdict", request_id=2, entity_id="C1", verdict="repaired"),
]


def two_arms() -> dict:
    truth = {"horizon_h": 100.0, "segments": SEGMENTS}
    return {
        "status_quo": (truth | {"events": [fault(60.0, "sort")]}, wafers()),
        "spc": (truth | {"events": [fault(35.0, "engineer")]}, wafers()),
    }


@pytest.fixture
def result() -> dict:
    return score_job(SPC_EVENTS, two_arms(), load("costs"))


def test_score_counts_wafers_from_first_hit_to_correct_lead(result):
    sq, spc = result["score"]["status_quo"], result["score"]["spc"]
    assert sq["wafers"] == [4] and sq["detected"] == [False]  # 13, 20, 30, 40 h
    assert (
        sq["windows"][0]["stop_kind"] == "sort_repair"
        and sq["windows"][0]["before_hit"] == 1
    )
    assert spc["wafers"] == [3] and spc["detected"] == [True]  # 13, 20, 30 h
    assert spc["windows"][0]["stop_h"] == 31.0 and spc["lost_t_h"] == [13.0, 20.0, 30.0]
    assert spc["wrong_inspections"] == 1 and spc["false_leads"] == 1


def test_money_saving_matches_hand_computation(result):
    # Status quo: 4 wafers + a sort investigation of C1 (2 h x 0.07 wph x $1,000 down,
    # 1 SEM h at $107, 2 engineer h at $55) = 4,000 + 357. SPC: 3 wafers, 2 held hours
    # of C2 at 0.01 wph, an inspection of C2 (20 + 107 + 110) and of C1 (357).
    sq_usd, spc_usd = 4000 + 357, 3000 + 20 + 237 + 357
    saving = result["score"]["spc"]["saving"]
    assert saving["saved"]["low"] == pytest.approx(sq_usd - spc_usd)
    assert saving["grid"]["low"]["1000"] == pytest.approx(sq_usd - spc_usd)
    assert saving["first_faults"] == pytest.approx(1000.0) and saving["unearned"] == {}
    assert result["score"]["status_quo"]["saving"] == {
        "reference": True,
        "cost": result["score"]["status_quo"]["saving"]["cost"],
    }


def test_truth_view_has_contract_fields(result):
    truth = result["truth"]
    assert truth["faults"][0] == {
        "entity_id": "C1",
        "type": "single_bad_chamber",
        "onset_h": 10.0,
        "first_hit_h": 12.0,
        "end_h": 60.0,
        "sort_h": 36.0,
        "size_nm": -1.5,  # results read by fault size
    }
    assert truth["culprits"] == ["C1"] and truth["lost"] == [
        {"entity_id": "C1", "t_h": 13.0}
    ]
    assert (
        truth["mix_switch_h"] == [50.0]
        and truth["segments"][0]["scenario"] == "single_bad_chamber"
    )
    assert truth["arm"] == "status_quo"  # the reference arm's fab: its end_h, its lost


def test_inspection_usd_gauge_down_time_at_sem_rate():
    table = load("costs")
    total, down = inspection_usd([{"kind": "gauge", "wph": 99.0}], table, "low", 1000.0)
    assert down == pytest.approx(4 * 107.0) and total == pytest.approx(
        4 * 107.0 + 2 * 55.0
    )


def test_by_week_bins_and_clips():
    assert by_week([1.0, 170.0, 400.0], 336.0) == [1, 2]


def test_any_verdict_without_a_fault_is_a_wrong_inspection():
    # L5 (coordinator, Nov 18): the engineer found no tool fault and it still cost money
    events = [
        e | {"data": e["data"] | {"verdict": "real_difference_not_tool_fault"}}
        if e["data"].get("verdict") == "no_fault_found"
        else e
        for e in SPC_EVENTS
    ]
    spc = score_job(events, two_arms(), load("costs"))["score"]["spc"]
    assert spc["wrong_inspections"] == 1


# A fault's count stops at the first inspection request on
# its culprit sent at or after onset, or when an inspection of it begins then from an
# earlier request (whichever comes first); rank 1 alone no longer stops it.
H1_FAULT = {"entity_id": "C1", "entity_type": "etch_chamber", "onset_h": 10.0}
H1_FAULT |= {"end_h": 40.0, "first_affected_h": 12.0, "first_sorted_h": None}
H1_FAULT |= {"repaired_by": "engineer"}
H1_WAFERS = pd.DataFrame({"chamber": ["C1"] * 5, "etch_end_h": [12, 15, 20, 30, 35]})


def inspection(t_h: float, kind: str, request_id: int = 7) -> dict:
    return ev(t_h, kind, request_id=request_id, kind="inspect", entity_id="C1")


def test_window_counts_until_the_culprits_first_inspection_request():
    # C1 is rank 1 from 5 h; a cool-down holds its request to 30 h
    events = [lead(5.0, "C1"), inspection(30.0, "request")]
    out, counted, found = window(H1_FAULT, events, H1_WAFERS, 100.0)
    assert found and out["stop_h"] == 30.0 and counted == [12.0, 15.0, 20.0]
    assert out["after_hit"] == 2


def test_window_stops_when_an_earlier_requests_inspection_begins_after_onset():
    carried = [inspection(14.0, "action")]  # its request is in the earlier job's log
    for events in ([inspection(8.0, "request")] + carried, carried):
        out, counted, found = window(H1_FAULT, events, H1_WAFERS, 100.0)
        assert found and out["stop_h"] == 14.0 and counted == [12.0]


def test_window_lead_standing_at_onset_does_not_stop_the_count():
    events = [lead(5.0, "C1"), inspection(3.0, "request"), inspection(5.0, "action")]
    out, counted, found = window(H1_FAULT, events, H1_WAFERS, 100.0)
    assert not found and out["stop_h"] == 40.0 and len(counted) == 5
    assert out["stop_kind"] == "repair" and out["after_hit"] == 0


def test_carried_hold_and_inspection_price_like_their_request(result):
    # Request 1 was sent in the earlier job, its hold and verdict here
    own = {"entity_type": "etch_chamber", "entity_id": "C2"}
    carried = []
    for e in SPC_EVENTS:
        if e["data"].get("request_id") != 1:
            carried.append(e)
        elif e["kind"] != "request":  # not in this log; its hold and verdict say C2
            carried.append(e | {"data": e["data"] | own})
    again = score_job(carried, two_arms(), load("costs"))
    assert again["score"]["spc"]["saving"] == result["score"]["spc"]["saving"]


def test_window_counts_the_lot_that_ran_on_after_the_repair_began():
    # Rerun A/B: the lot on the culprit at its repair ran on with the fault (19 and 38
    # lost wafers in no window); the fab etches a lot's wafers at track-in
    fault = H1_FAULT | {"event_id": 0}
    times = [12.0, 15.0, 20.0, 30.0, 35.0, 40.5, 41.0, 60.0]
    touched = [json.dumps([0] if t < 42 else []) for t in times]
    wafers = pd.DataFrame({"chamber": "C1", "etch_end_h": times, "event_ids": touched})
    out, counted, found = window(fault, [], wafers, 100.0)
    assert not found and counted == times[:-1] and out["stop_h"] >= 41.0
    found_early = window(fault, [inspection(30.0, "request")], wafers, 100.0)
    assert found_early[1] == [12.0, 15.0, 20.0]  # after the request: not counted
