"""WM2 gate harness: chamber-model predictors, lot-yield baselines, blinding."""

from __future__ import annotations

import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wm2.tables import Released
from wm2.wm2_data import LineSnapshot
from wm2.wm2_gate import (
    LOGISTIC_FEATURES,
    chamber_plan,
    chamber_predictor,
    chamber_recent_lot_predictor,
    fit_logistic_lot_model,
    fit_lot_prior,
    flow_saved,
    line_rates,
    lot_yield_rows,
    pending_lots,
    prior_lot_predictor,
    summarize_lot_yield,
)


def test_chamber_plan_hold_reroute_clean_hours_and_wafers():
    actions, wafers = chamber_plan("hold", 12.0, 48.0, 6.0, 4.0)
    assert (actions[:12] == 1).all() and (actions[12:] == 0).all()
    assert wafers[:12].sum() == 0 and np.isclose(wafers[12:].sum(), 36 * 4.0)
    reroute, _ = chamber_plan("reroute", 12.0, 48.0, 6.0, 4.0)
    np.testing.assert_array_equal(reroute, actions)
    clean, clean_wafers = chamber_plan("wet_clean", 0.0, 48.0, 6.0, 4.0)
    assert (clean[:6] == 2).all() and clean_wafers[:6].sum() == 0
    with pytest.raises(ValueError, match="unknown action"):
        chamber_plan("teleport", 0.0, 48.0, 6.0, 4.0)


def test_chamber_plan_inspect_repair_holds_then_resets_only_if_repaired():
    actions, wafers = chamber_plan("inspect_repair", 2.0, 48.0, 6.0, 4.0, repair_h=8.0)
    assert (actions[:2] == 1).all() and (actions[2:] == 0).all()
    assert np.isclose(wafers.sum(), 46 * 4.0)
    fixed, fixed_wafers = chamber_plan(
        "inspect_repair", 2.0, 48.0, 6.0, 4.0, repair_h=8.0, repaired=True
    )
    assert (fixed[:2] == 1).all() and (fixed[2:10] == 2).all()
    assert (fixed[10:] == 0).all() and np.isclose(fixed_wafers.sum(), 38 * 4.0)
    with pytest.raises(ValueError, match="repair_h"):
        chamber_plan("inspect_repair", 2.0, 48.0, 6.0, 4.0, repaired=True)


class _FakeTracker:
    """Loses 1% of every wafer etched before any clean or repair; counts refreshes.

    Its belief that the chamber is out of spec (and so would be repaired) is 25%.
    """

    def __init__(self) -> None:
        self.refreshes = 0
        self.hours = pd.DataFrame()
        self.trackers = {}

    def refresh(self, data) -> None:
        self.refreshes += 1
        self.hours = pd.DataFrame(
            {"chamber_id": "C1", "hour": np.arange(100), "wafers": 4}
        )
        self.trackers = {"C1": object()}

    def expected_lost(self, chamber, actions, wafers) -> float:
        reset = np.flatnonzero(np.asarray(actions) == 2)
        end = reset[0] if len(reset) else len(wafers)
        return float(np.sum(wafers[:end]) * 0.01)

    def prognosis(self, chamber, horizon_h=72.0) -> dict[str, float]:
        return {"p_within": 0.25}


def test_chamber_predictor_inspect_repair_mixes_by_belief_out_of_spec():
    predict = chamber_predictor(_FakeTracker(), horizon_h=48.0, clean_h=6.0, repair_h=8)
    spec = SimpleNamespace(kind="inspect_repair", hours=2.0)
    lost = predict(Released({}), 100.0, "C1", "etch", spec)["wafers_lost"]
    # Not repaired (75%): 46 h x 4 wafers x 1%; repaired (25%): nothing after reset.
    assert math.isclose(lost, 0.75 * 46 * 4 * 0.01)


def test_chamber_predictor_refreshes_once_per_view_and_ignores_dep_tools():
    tracker = _FakeTracker()
    predict = chamber_predictor(tracker, horizon_h=48.0, clean_h=6.0, repair_h=8.0)
    data = Released({})
    none = SimpleNamespace(kind="none", hours=0.0)
    hold = SimpleNamespace(kind="hold", hours=12.0)
    lost_none = predict(data, 100.0, "C1", "etch", none)["wafers_lost"]
    lost_hold = predict(data, 100.0, "C1", "etch", hold)["wafers_lost"]
    assert tracker.refreshes == 1
    assert math.isclose(lost_none, 48 * 4 * 0.01)
    assert math.isclose(lost_none - lost_hold, 12 * 4 * 0.01)
    assert predict(data, 100.0, "TDEP", "dep", hold) == {"wafers_lost": 0.0}
    assert predict(data, 100.0, "C9", "etch", hold) == {"wafers_lost": 0.0}
    predict(Released({}), 101.0, "C1", "etch", none)
    assert tracker.refreshes == 2


def _lots(as_of: float | None) -> pd.DataFrame:
    """Four lots on chambers 0 and 1; lots c and d are etched but not yet sorted."""
    lots = pd.DataFrame(
        {
            "lot_id": ["a", "b", "c", "d"],
            "product": ["prod_a", "prod_a", "prod_a", "prod_c_v2"],
            "supplier": ["sup_1", "sup_1", "sup_1", "sup_2"],
            "etch_node": [0, 1, 0, 1],
            "fail": [0.2, 0.0, 0.6, 0.1],
            "fail_known_h": [400.0, 300.0, 600.0, math.inf],
            "sort_h": [400.0, 300.0, 600.0, np.nan],
        }
    )
    if as_of is not None:
        hidden = lots["fail_known_h"] > as_of
        lots.loc[hidden, ["fail", "sort_h"]] = np.nan
    return lots


def _snap(as_of: float) -> LineSnapshot:
    return LineSnapshot(as_of, {}, {}, np.zeros((1, 1)), {}, _lots(as_of))


def test_pending_lots_only_etched_unsorted_and_sorted_later():
    pending = pending_lots(_snap(500.0), _lots(None))
    assert pending["lot_id"].tolist() == ["c"]
    assert pending["true_fail"].tolist() == [0.6]


def test_lot_baselines_prior_and_chamber_recent():
    prior = fit_lot_prior([_lots(None)])
    assert math.isclose(prior["by_group"]["prod_a|sup_1"], (0.2 + 0.0 + 0.6) / 3)
    snap = _snap(500.0)
    pending = pd.DataFrame(
        {
            "lot_id": ["c", "x"],
            "product": ["prod_a", "prod_z"],
            "supplier": ["sup_1", "sup_9"],
            "etch_node": [0, 5],
        }
    )
    np.testing.assert_allclose(
        prior_lot_predictor(prior)(None, snap, pending),
        [prior["by_group"]["prod_a|sup_1"], prior["overall"]],
    )
    # Chamber 0's lot sorted at 400 h is within a week of 500 h; chamber 5 has none.
    recent = chamber_recent_lot_predictor(prior)(None, snap, pending)
    np.testing.assert_allclose(recent, [0.2, prior["overall"]])


def test_lot_yield_rows_error_is_pred_minus_true():
    prior = fit_lot_prior([_lots(None)])
    rows = lot_yield_rows(
        7,
        "none",
        _snap(500.0),
        _lots(None),
        Released({}),
        {"prior": prior_lot_predictor(prior)},
    )
    assert len(rows) == 1
    assert math.isclose(rows["error"].iloc[0], prior["by_group"]["prod_a|sup_1"] - 0.6)
    summary = summarize_lot_yield(rows)
    assert set(summary["scenario"]) == {"none", "all"}


def test_wm2_modules_never_import_fault_or_scoring_code():
    """Style guide test (d): world-model code cannot reach the sealed fault side.
    Standalone: WM2 imports nothing of the fab code at all."""
    code = (
        "import sys, wm2, wm2.wm2_data, wm2.wm2_gate, wm2.wm2_e4, wm2.wm2_ship\n"
        "import wm2.wm2_workers\n"
        "bad = [m for m in sys.modules if m.split('.')[0] == 'ai_semi']\n"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def _rates() -> dict:
    """Dep X feeds chamber A (6 lots) and B (2); dep Z feeds B (2) and C (6).
    A loses 20% at sort, B and C 5%, the fleet 10%."""
    flows = pd.DataFrame({"A": [6, 0], "B": [2, 2], "C": [0, 6]}, index=["X", "Z"])
    return {
        "chamber_wph": pd.Series({"A": 4.0, "B": 4.0, "C": 4.0}),
        "dep_wph": pd.Series({"X": 6.0, "Z": 6.0}),
        "flows": flows,
        "share": flows.div(flows.sum(axis=1), axis=0),
        "chamber_loss": pd.Series({"A": 0.2, "B": 0.05, "C": 0.05}),
        "dep_loss": pd.Series({"X": 0.1625, "Z": 0.05}),
        "fleet_loss": 0.1,
    }


@pytest.mark.parametrize(
    ("entity", "entity_type", "kind", "hours", "expected"),
    [
        # A's lots all come from X; without A, X sends them to B (5%).
        ("A", "etch", "reroute", 12.0, 4 * 12 * (0.2 - 0.05)),
        ("A", "etch", "wet_clean", 0.0, 4 * (48 - 6) * (0.2 - 0.1)),
        ("A", "etch", "inspect_repair", 2.0, 4 * (48 - 2 - 8) * (0.2 - 0.1)),
        ("A", "etch", "hold", 12.0, 0.0),
        # Rerouting B spills its X half onto A and its Z half onto C.
        ("B", "etch", "reroute", 12.0, 4 * 12 * (0.05 - (0.5 * 0.2 + 0.5 * 0.05))),
        # X's route loses 0.75*0.2 + 0.25*0.05; Z's 0.05.
        ("X", "dep", "reroute", 12.0, 6 * 12 * (0.1625 - 0.05)),
        ("B", "etch", "wet_clean", 0.0, 0.0),
    ],
)
def test_flow_saved_hand_computed(entity, entity_type, kind, hours, expected):
    saved = flow_saved(_rates(), entity, entity_type, kind, hours, 48.0, 6.0, 8.0)
    assert math.isclose(saved, expected, abs_tol=1e-9)


def test_flow_saved_dep_inspect_repair_and_unknown_inputs_raise():
    saved = flow_saved(_rates(), "X", "dep", "inspect_repair", 2.0, 48.0, 6.0, 8.0)
    assert math.isclose(saved, 6 * (48 - 2 - 8) * (0.1625 - 0.1))
    with pytest.raises(ValueError, match="unknown action"):
        flow_saved(_rates(), "A", "etch", "teleport", 2.0, 48.0, 6.0, 8.0)
    with pytest.raises(ValueError, match="entity type"):
        flow_saved(_rates(), "M1", "metrology", "hold", 2.0, 48.0, 6.0, 8.0)


def test_line_rates_from_released_lot_history_and_sort():
    history, sort = [], []
    plan = [("L1", "X", "A", 0.4), ("L2", "X", "A", 0.0), ("L3", "Z", "B", 0.0)]
    plan += [("L4", "Z", "B", 0.0)]
    for i, (lot, dep, chamber, fail) in enumerate(plan):
        history.append(dict(lot_id=lot, step="dep", tool_id=dep, chamber_id=dep,
                            move_out_h=10.0 + i, known_at_h=10.0 + i))  # fmt: skip
        history.append(dict(lot_id=lot, step="etch", tool_id="T", chamber_id=chamber,
                            move_out_h=20.0 + i, known_at_h=20.0 + i))  # fmt: skip
        for w in range(25):
            sort.append(dict(lot_id=lot, wafer_uid=f"{lot}.{w}", known_at_h=150.0,
                             **{"pass": w >= 25 * fail}))  # fmt: skip
    data = Released(
        {"lot_history": pd.DataFrame(history), "sort": pd.DataFrame(sort)}
    ).cut(as_of_h=160.0)
    rates = line_rates(data, window_h=160.0)
    assert math.isclose(rates["fleet_loss"], 10 / 100)
    assert math.isclose(rates["chamber_loss"]["A"], 10 / 50)
    assert math.isclose(rates["chamber_loss"]["B"], 0.0)
    assert math.isclose(rates["chamber_wph"]["A"], 50 / 160.0)
    assert rates["share"].loc["X", "A"] == 1.0 and rates["flows"].loc["Z", "B"] == 2


def test_logistic_lot_model_learns_chamber_rate_effect():
    rng = np.random.default_rng(0)
    n = 2000
    chamber = rng.uniform(0.0, 0.4, n)
    samples = pd.DataFrame(
        {
            "chamber_rate": chamber,
            "dep_rate": rng.uniform(0.0, 0.2, n),
            "prior": np.full(n, 0.05),
            "chamber_known": 1.0,
            "dep_known": 1.0,
        }
    )
    samples["fail"] = np.clip(0.02 + 0.8 * chamber + rng.normal(0, 0.02, n), 0, 1)
    model = fit_logistic_lot_model(samples)
    low = samples.iloc[:1][list(LOGISTIC_FEATURES)].assign(chamber_rate=0.0)
    high = low.assign(chamber_rate=0.4)
    p_low = model.predict_proba(low.to_numpy(float))[0, 1]
    p_high = model.predict_proba(high.to_numpy(float))[0, 1]
    assert p_low < 0.1 < 0.25 < p_high
