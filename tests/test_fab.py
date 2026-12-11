"""FabLine: routing, holds, inspections, metrology requests, sort repairs, truth."""

from __future__ import annotations

import importlib.util
import json
import pickle
import sys

import numpy as np
import pandas as pd
import pytest

from ai_semi.adapters.small import decode_wafer_map
from ai_semi.config import ROOT, merge
from ai_semi.fab.flow import p_chart_limit
from ai_semi.fab.plans import apply_all
from ai_semi.released import ReleasedTables
from ai_semi.types import Action


def run_to_end(fab) -> list:
    rows = []
    while fab.now_h() < fab.horizon_h:
        rows += fab.advance(4.0)
    return rows


def test_fabline_releases_every_source(make_fab):
    rows = run_to_end(make_fab(days=7.0))
    sources = {r.source for r in rows}
    expected = {"lot_history", "dep", "litho", "sensor", "defect", "metrology"}
    assert expected | {"maintenance", "sort"} <= sources


def test_fabline_hold_skips_machine(make_fab):
    def sensor_rows(hold: bool) -> list:
        fab = make_fab(days=2.0)
        if hold:
            fab.act(Action("hold", "etch_chamber", chamber, until_h=24.0))
        return [r for r in fab.advance(24.0) if r.source == "sensor"]

    chamber = next(
        e["id"] for e in make_fab(days=1.0).entities() if e["kind"] == "etch_chamber"
    )
    assert any(r.values["chamber_id"] == chamber for r in sensor_rows(False))
    assert not any(r.values["chamber_id"] == chamber for r in sensor_rows(True))


def test_fabline_inspect_repairs_active_fault_else_no_fault(make_fab):
    fab = make_fab(days=4.0)
    fab.advance(60.0)
    event = next(e for e in fab.plan.events if e.onset_h is not None)
    entity_type, culprit = event.culprit()
    other = next(
        e["id"]
        for e in fab.entities()
        if e["kind"] == "etch_chamber" and e["id"] != culprit
    )
    fab.act(Action("inspect", "etch_chamber", other, request_id=1))
    fab.act(Action("inspect", entity_type, culprit, request_id=2))
    verdicts = {
        r.values["request_id"]: r.values["verdict"]
        for r in fab.advance(1.0)
        if r.source == "maintenance" and r.values["kind"] == "engineer_verdict"
    }
    assert verdicts == {1: "no_fault_found", 2: "repaired"}
    assert event.repaired_by == "engineer" and event.end_h == pytest.approx(60.0)


def sized(fab_cfg: dict, size_nm: float, **extra) -> dict:
    """The fab config with every fault ``size_nm`` from the CD target."""
    return merge(fab_cfg, {"faults": {"size_nm": [size_nm, size_nm]}} | extra)


def test_p_chart_limit_at_the_healthy_fail_share():
    limit = p_chart_limit(0.055, 25)  # 19.2%, 5 of 25 cross it
    assert limit == pytest.approx(0.192, abs=5e-4) and 4 / 25 < limit < 5 / 25


def test_fabline_status_quo_repairs_once_sort_shows_a_bad_lot_from_the_culprit(
    make_fab, fab_cfg
):
    """The first lot run on the culprit during the fault whose
    failed wafers cross the p chart's limit, once it is all sorted, plus the delay."""
    fab = make_fab(days=12.0, cfg=sized(fab_cfg, 3.0))
    run_to_end(fab)
    first, n = fab.plan.events[0], fab_cfg["timeline"]["wafers_per_lot"]
    limit = p_chart_limit(fab_cfg["maintenance"]["sort_repair_fail_share"], n)
    culprit = first.culprit()[1]
    lots = {}
    for rec in fab.maker.records.values():
        lots.setdefault(rec["lot_id"], []).append(rec)
    shown = [
        max(r["sort_h"] for r in recs)
        for recs in lots.values()
        if len(recs) == n
        and all("sort_h" in r for r in recs)
        and any(
            r["chamber"] == culprit and first.onset_h <= r["etch_end_h"] < first.end_h
            for r in recs
        )
        and sum(not r["passed"] for r in recs) > limit * n
    ]
    delay = fab_cfg["maintenance"]["status_quo_repair_delay_h"]
    assert first.repaired_by == "sort"
    assert first.end_h == pytest.approx(min(shown) + delay)
    assert first.end_h > first.first_sorted_h + delay  # not at the first touched wafer


def test_fault_too_small_to_cross_the_p_chart_limit_is_never_repaired_by_sort(
    make_fab, fab_cfg
):
    share = {"maintenance": {"sort_repair_fail_share": 0.4}}  # limit 18 of 25
    fab = make_fab(days=12.0, cfg=sized(fab_cfg, 0.5, **share))
    run_to_end(fab)
    first = fab.plan.events[0]
    assert first.onset_h is not None and first.end_h is None


def test_fabline_metrology_requests_capped_per_day(make_fab, fab_cfg):
    fab = make_fab(days=2.0)
    rows = fab.advance(20.0)
    uids = [r.values["wafer_uid"] for r in rows if r.source == "sensor"][:40]
    fab.act(Action("metrology", uids=uids))
    readings = [
        r
        for r in fab.advance(10.0)
        if r.source == "metrology" and r.values["requested"]
    ]
    assert len(readings) == fab_cfg["observe"]["request_budget_per_day"]


def test_fabline_finish_writes_sealed_truth(make_fab, fab_cfg, tmp_path):
    fab = make_fab(days=10.0, cfg=sized(fab_cfg, 3.0))
    run_to_end(fab)
    summary = fab.finish(str(tmp_path))
    truth = json.loads((tmp_path / "truth.json").read_text())
    wafers = pd.read_parquet(tmp_path / "wafers.parquet")
    assert summary["wafers"] == len(wafers) > 0 and truth["events"]
    assert wafers["lost_to_fault"].sum() > 0, "a 3 nm fault fails wafers at sort"
    assert not wafers.loc[~wafers["affected"], "lost_to_fault"].any()
    assert all(abs(e["params"]["size_nm"]) == 3.0 for e in truth["events"])


def test_fault_size_is_nm_from_the_cd_target_with_its_sign(make_fab, fab_cfg):
    """y's zero is the data mean (45.23 nm), so a size is where
    the faulty tool's CD centres, measured from the 45.0 nm target."""
    fab = make_fab(days=21.0)
    lo, hi = fab_cfg["faults"]["size_nm"]
    off_target = fab.pools.cd_mean_nm - fab_cfg["spec"]["cd_target_nm"]
    sizes = [e.params for e in fab.plan.events if e.kind != "post_wet_clean_defects"]
    assert sizes
    for p in sizes:
        assert lo <= abs(p["size_nm"]) <= hi and p["sign"] == np.sign(p["size_nm"])
        assert p["shift_nm"] == pytest.approx(p["size_nm"] - off_target)


def test_fault_moves_the_cd_by_its_shift_and_two_sensors_by_the_stated_ratio(
    make_fab, fab_cfg
):
    fab = make_fab(days=21.0)
    event, pools = fab.plan.arm(0, 1.0), fab.pools
    p = event.params
    values = {"y": 0.0} | {s: 0.0 for s in pools.sensors}
    ctx = ("etch", 1e6, p["chamber"], "", 0, 0.0)  # past any ramp
    apply_all([event.perturbation], values, pools.unit, ctx)
    assert values["y"] * pools.cd_mean_nm == pytest.approx(p["shift_nm"])
    ratio = fab_cfg["faults"]["sensor_share"] * abs(p["shift_nm"]) / pools.cd_sd_nm
    moved = [values[s] / pools.sd[s] for s in p["sensors"]]
    assert moved == pytest.approx([ratio, ratio])


def test_benign_drift_between_cleans_is_sized_in_nm_of_cd(make_fab, fab_cfg):
    fab = make_fab(days=1.0)
    lo, hi = fab_cfg["benign"]["drift_nm_per_100_wafers"]
    drifts = [p for p in fab.benign if p.kind == "drift"]
    assert len(drifts) == len(fab.layout.chambers)
    for pert in drifts:
        values = {"y": 0.0} | {s: 0.0 for s in fab.pools.sensors}
        ctx = ("etch", 1.0, pert.machine, "", 400, 0.0)  # by a 400-wafer clean
        apply_all([pert], values, fab.pools.unit, ctx)
        assert -4 * hi <= values["y"] * fab.pools.cd_mean_nm <= -4 * lo


def test_every_wafer_outside_the_cd_spec_fails_sort_fault_or_not(make_fab, fab_cfg):
    fab = make_fab(scenario="none", days=3.0)
    run_to_end(fab)
    lo, hi = fab_cfg["spec"]["cd_limits_nm"]
    recs = [r for r in fab.maker.records.values() if "etch_end_h" in r]
    out = [r for r in recs if not lo <= r["cd_final_nm"] <= hi]
    assert out and all(not r["passed"] and r["loss_cause"] == "cd_spec" for r in out)
    share = sum(not r["passed"] for r in recs) / len(recs)
    assert 0.01 < share < 0.10  # the course data: 20 of 465 measured wafers outside


def test_final_cd_is_the_etch_cd_plus_the_scanners_shift(make_fab):
    """One spec, on the final CD: the etch value already is the
    course's final CD; a scanner fault's shift adds to it."""
    fab = make_fab(scenario="scanner_drift", days=4.0)
    run_to_end(fab)
    zero = fab.pools.cd_mean_nm
    recs = [r for r in fab.maker.records.values() if "etch_end_h" in r]
    assert any(r["cd"] != r["cd_nominal"] for r in recs)
    for r in recs:
        final = zero * (1 + r["y"] + r["cd"] - r["cd_nominal"])
        assert r["cd_final_nm"] == pytest.approx(final)


def test_defect_rows_carry_physical_defects_only_and_sort_rows_the_full_map(make_fab):
    """The spec-failure map showed on the in-line defect row, ~132 h before sort."""
    fab = make_fab(days=8.0)  # sort comes 120-168 h after etch
    rows = run_to_end(fab)
    sort = {r.values["wafer_uid"]: r.values for r in rows if r.source == "sort"}
    defect = {r.values["wafer_uid"]: r.values for r in rows if r.source == "defect"}
    assert sort and all(len(v["map_packed"]) == 128 for v in sort.values())
    both = defect.keys() & sort.keys()
    records = fab.maker.records
    failed = [u for u in both if records[u]["loss_cause"] == "cd_spec"]
    assert failed
    for uid in both:
        physical = decode_wafer_map(defect[uid]["map_packed"])
        dies = decode_wafer_map(sort[uid]["map_packed"])
        assert (dies >= physical).all() and physical.sum() == defect[uid][
            "defect_count"
        ]
        if uid in failed:
            assert dies.sum() > physical.sum()


def test_pools_post_clean_offset_adds_to_the_etch_value_not_replaces_it(make_fab):
    pools = make_fab(days=1.0).pools
    group = sorted(pools.seq)[0]
    for wsc in (0, 5, 9):
        on = pools.etch([group, 40, 2], wsc, np.random.default_rng(1))
        off = pools.etch([group, 40, -1], wsc, np.random.default_rng(1))
        assert on["y"] - off["y"] == pytest.approx(pools.curves[2][wsc])


def test_fabline_no_fault_scenario_has_no_events(make_fab, tmp_path):
    fab = make_fab(scenario="none", days=2.0)
    run_to_end(fab)
    fab.finish(str(tmp_path))
    assert json.loads((tmp_path / "truth.json").read_text())["events"] == []


def test_fabline_benign_off_changes_only_sensor_values(make_fab, fab_cfg):
    calm = make_fab(
        scenario="none", days=1.0, cfg=merge(fab_cfg, {"benign": {"enabled": False}})
    )
    noisy = make_fab(scenario="none", days=1.0)
    rows_calm, rows_noisy = run_to_end(calm), run_to_end(noisy)
    lots = [
        [r.values["lot_id"] for r in rows if r.source == "lot_history"]
        for rows in (rows_calm, rows_noisy)
    ]
    assert lots[0] == lots[1]


def wm2_tables_module():
    """``wm2/tables.py`` alone (the wm2 package import would load torch)."""
    name = "wm2_tables_only"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "src" / "wm2" / "tables.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_fabline_tables_pass_wm2_check_tables(make_fab):
    wm2 = wm2_tables_module()
    released = ReleasedTables()
    released.add(run_to_end(make_fab(days=7.0)))
    frames = {source: released.table(source) for source in wm2.COLUMNS}
    wm2.check_tables(frames)
    assert all(len(frame) for frame in frames.values())
    assert {"etch_depth", "film"} <= set(frames["metrology"]["kind"])
    assert frames["defect"]["map_packed"].map(len).eq(128).all()
    sensor = frames["sensor"]
    assert (
        sensor["wafer_uid"] == sensor["lot_id"] + "." + sensor["slot"].astype(str)
    ).all()
    history = frames["lot_history"]
    dep = history[history["step"] == "dep"]
    assert (dep["tool_id"] == dep["chamber_id"]).all() and (
        dep["queue_wait_h"] == 0
    ).all()
    assert (history["queue_wait_h"] >= 0).all()  # WM2: ready = track-in - wait


def test_fabline_resume_carries_on_like_the_line_itself(make_fab, tables, tmp_path):
    from ai_semi.fab.line import FabLine
    from ai_semi.fab.process import Scheduled

    fab = make_fab(days=1.0)
    run_to_end(fab)
    fab.finish(str(tmp_path))
    args = (fab.cfg, tables, 7, "single_bad_chamber", Scheduled(fab.cfg["maintenance"]))
    resumed = FabLine.resume(str(tmp_path / "state.pkl"), *args, 1.0)
    assert resumed.now_h() == pytest.approx(24.0)
    assert resumed.horizon_h == pytest.approx(48.0) and len(resumed.segments) == 2
    fab.extend({"days": 1.0, "seed": 7, "scenario": "single_bad_chamber"})
    same, carried = run_to_end(fab), run_to_end(resumed)
    assert len(carried) > 100 and all(r.known_at_h > 24.0 for r in carried)
    assert [(r.source, r.known_at_h, r.values.get("wafer_uid")) for r in carried] == [
        (r.source, r.known_at_h, r.values.get("wafer_uid")) for r in same
    ]


def _row_key(row) -> bytes:
    """Exact bytes of a row (floats, NaN and defect-map bytes included)."""
    return pickle.dumps((row.source, row.known_at_h, sorted(row.values.items())))


@pytest.mark.parametrize("seed, days", [(5001, 3.0), (830416, 21.0)])  # MVP run A
def test_fault_leaves_rows_before_its_onset_unchanged(make_fab, seed, days):
    faulty, clean = make_fab(seed, days=days), make_fab(seed, "none", days=days)
    onset = faulty.plan.events[0].planned_h
    until = min(onset + 48.0, faulty.horizon_h)
    rows = [run.advance(until) for run in (faulty, clean)]

    def before(batch: list) -> list[str]:
        times = ("end_h", "measured_h", "move_out_h")
        when = [
            next((r.values[k] for k in times if k in r.values), r.known_at_h)
            for r in batch
        ]
        return sorted(
            _row_key(r) for r, t in zip(batch, when, strict=True) if t < onset
        )

    assert before(rows[0]) == before(rows[1])
    assert any(r.source == "sensor" for r in rows[0])  # rows exist on both sides
    assert {_row_key(r) for r in rows[0]} != {_row_key(r) for r in rows[1]}  # it acts


def test_hold_or_repair_stops_every_wafer_not_yet_started(make_fab, fab_cfg):
    # Rerun 2, A: 36 and 47 wafers ran on the culprit after its repair, because a lot's
    # wafers were all run at track-in (up to 7 h ahead) and lots overlap on a machine
    fab = make_fab(days=4.0)
    fab.advance(60.0)
    event = next(e for e in fab.plan.events if e.onset_h is not None)
    entity_type, culprit = event.culprit()
    for chamber in fab.layout.chambers:
        if chamber != culprit:
            fab.act(Action("hold", "etch_chamber", chamber, until_h=70.0))
    fab.act(Action("inspect", entity_type, culprit, request_id=1))  # repaired, down
    repaired = 60.0 + fab_cfg["maintenance"]["repair_duration_h"]
    fab.advance(20.0)
    for uid, rec in fab.maker.records.items():
        if "etch_end_h" in rec:
            start = rec["etch_end_h"] - 1.0 / fab.layout.machines[rec["chamber"]].wph
            until = repaired if rec["chamber"] == culprit else 70.0
            assert not 60.0 + 1e-9 < start < until - 1e-9, (uid, rec["chamber"])
            if rec["chamber"] == culprit and start > 60.0 + 1e-9:
                assert not rec["event_ids"], uid  # the repaired fault is gone


def test_fabline_truth_has_no_wafer_past_the_horizon(make_fab, tmp_path):
    fab = make_fab(days=2.0)  # rerun 2, A: 13 truth wafers stamped after 504 h
    run_to_end(fab)
    fab.finish(str(tmp_path))
    wafers = pd.read_parquet(tmp_path / "wafers.parquet")
    assert len(wafers) and wafers["etch_end_h"].max() <= fab.horizon_h


def lot_spans(rows: list, step: str) -> dict[str, list[tuple]]:
    """(track-in, move-out, queue wait) of each lot, by machine, in time order."""
    spans = {}
    for r in rows:
        v = r.values
        if r.source == "lot_history" and v["step"] == step:
            span = (v["track_in_h"], v["move_out_h"], v["queue_wait_h"])
            spans.setdefault(v["chamber_id"], []).append(span)
    return {k: sorted(v) for k, v in spans.items()}


def test_single_wafer_machines_run_one_lot_at_a_time_dep_tools_may_overlap(make_fab):
    # One lot at a time, as in a real fab; before this, chambers ran overlapping lots
    rows = run_to_end(make_fab(days=3.0))
    waits = []
    for step in ("litho", "etch"):
        for machine, spans in lot_spans(rows, step).items():
            pairs = zip(spans, spans[1:], strict=False)
            assert all(a[1] <= b[0] + 1e-9 for a, b in pairs), (step, machine)
            waits += [w for *_, w in spans]
    assert max(waits) > 0 and min(waits) >= 0  # short queues, kept for WM2
    dep = lot_spans(rows, "dep").values()
    pairs = [p for s in dep for p in zip(s, s[1:], strict=False)]
    assert any(a[1] > b[0] for a, b in pairs)  # multi-station
    assert all(w == 0 for s in dep for *_, w in s)


def test_single_wafer_machine_rate_never_exceeds_its_wafers_per_hour(make_fab):
    fab = make_fab(days=3.0)
    run_to_end(fab)
    for column, time_col in (("chamber", "etch_end_h"), ("scanner", "litho_end_h")):
        ends = {}
        for rec in fab.maker.records.values():
            if time_col in rec:
                ends.setdefault(rec[column], []).append(rec[time_col])
        for mid, times in ends.items():
            gaps = np.diff(sorted(times))
            assert (gaps >= 1.0 / fab.layout.machines[mid].wph - 1e-9).all(), mid


def test_chambers_are_named_tool_chamber_letter_and_sisters_share_the_tool(fab_cfg):
    import re

    from ai_semi.fab.layout import Layout

    layout = Layout(fab_cfg["layout"], np.random.default_rng(3))
    for chamber in layout.chambers:  # "T15BD-A" read as two tools
        tool, letter = re.fullmatch(r"(T[0-9A-F]{4})-chamber-([AB])", chamber).groups()
        assert layout.machines[chamber].tool_id == tool
        sister = f"{tool}-chamber-{'B' if letter == 'A' else 'A'}"
        assert layout.sisters[chamber] == [sister]


def test_fabline_reroute_drains_queue_and_wet_clean_resets_chamber(
    make_fab, tables, tmp_path
):
    from ai_semi.fab.line import FabLine
    from ai_semi.fab.process import Scheduled

    fab = make_fab(days=2.0)
    expected_line_keys = set(fab.__dict__)
    expected_upkeep_keys = set(fab.upkeep.__dict__)
    chamber = fab.layout.chambers[0]
    for other in fab.layout.chambers[1:]:
        fab.act(Action("hold", "etch_chamber", other, at_h=0.0, until_h=12.0))
    fab.advance(12.0)
    m = fab.layout.machines[chamber]
    queued_lots = [item[0]["lot_id"] for item in m.queue]
    assert len(queued_lots) >= 1
    fab.act(Action("reroute", "etch_chamber", chamber, at_h=12.0, until_h=24.0))
    assert m.queue == [] and m.held_until == pytest.approx(24.0)
    other_chamber = fab.layout.chambers[1]
    m2 = fab.layout.machines[other_chamber]
    m2.wafers_since_clean = 123
    fab.act(Action("wet_clean", "etch_chamber", other_chamber, at_h=12.0))
    assert m2.wafers_since_clean == 0 and m2.down_until > 12.0
    rows = run_to_end(fab)
    maint_kinds = {
        (r.values["chamber_id"], r.values["kind"])
        for r in rows
        if r.source == "maintenance"
    }
    assert (chamber, "reroute") in maint_kinds
    assert (other_chamber, "wet_clean") in maint_kinds
    rerouted = [
        r.values["chamber_id"]
        for r in rows
        if r.source == "lot_history"
        and r.values["lot_id"] in set(queued_lots)
        and r.values["step"] == "etch"
    ]
    assert len(rerouted) == len(queued_lots) and all(c != chamber for c in rerouted)
    fab.finish(str(tmp_path))
    assert set(fab.__dict__) == expected_line_keys
    assert set(fab.upkeep.__dict__) == expected_upkeep_keys
    resumed = FabLine.resume(
        str(tmp_path / "state.pkl"),
        fab.cfg,
        tables,
        9,
        "none",
        Scheduled(fab.cfg["maintenance"]),
        1.0,
    )
    assert resumed.horizon_h == pytest.approx(72.0)


def test_fab_package_names_no_dataset():
    """The line reads data roles only; ``[pools.roles]`` names the datasets: the
    simulator is agnostic to them."""
    from ai_semi.registry import ADAPTERS

    names = {*ADAPTERS, "course vm", "wm-811k"}
    for path in sorted((ROOT / "src" / "ai_semi" / "fab").glob("*.py")):
        text = path.read_text().lower()
        assert not [n for n in names if n in text], f"{path.name} names a dataset"


def test_made_up_deposition_table_fills_the_dep_role(tables, fab_cfg):
    from ai_semi.fab.line import FabLine
    from ai_semi.fab.process import Scheduled
    from ai_semi.types import Table

    rng, n = np.random.default_rng(0), 60
    values = {"thick_a": rng.normal(size=n), "stress_b": rng.normal(size=n)}
    shared = {"dataset": "made_up", "kind": "dep", "group": "made_up", "label": np.nan}
    frame = pd.DataFrame(shared | {"order": np.arange(n)} | values)
    made_up = Table("made_up", frame, {"source": "test"}, {"values": list(values)})
    cfg = merge(fab_cfg, {"pools": {"roles": {"dep": "made_up"}}})
    maintenance = Scheduled(cfg["maintenance"])
    fab = FabLine(cfg, tables | {"made_up": made_up}, 5001, "none", maintenance, 1.0)
    dep = [r.values for r in run_to_end(fab) if r.source == "dep"]
    assert dep and all(set(values) <= set(row) for row in dep)
    assert not [k for row in dep for k in row if k.startswith("secom")]
