"""Scanner (litho / adi_cd) and gauge-offset tests for WM2."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wm2 import FabConstants, WM2Online
from wm2.tables import Released, check_tables
from wm2.wm2_data import extract_line, fit_refs, fit_scaler
from wm2.wm2_flow import action_plan, estimate_flow, simulate
from wm2.wm2_gauge import debias_metrology, estimate_gauge_bias, gauge_wafers_lost
from wm2.wm2_model import WM2Config
from wm2.wm2_online import OnlineConfig


def _synthetic_fab_tables(
    n_hours: int = 96,
    scanner_drift_on: str | None = None,
    gauge_offset_on: str | None = None,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Synthetic 3-dep x 3-scanner x 4-chamber x 2-gauge tables with known times."""
    rng = np.random.default_rng(seed)
    deps = ["D0", "D1", "D2"]
    scanners = ["S0", "S1", "S2"]
    chambers = ["T0-chamber-A", "T0-chamber-B", "T1-chamber-A", "T1-chamber-B"]
    gauges = ["G0", "G1"]
    products = ["prod_a", "prod_b"]
    suppliers = ["sup_1", "sup_2"]
    lot_hist, litho_rows, sensor_rows, met_rows, defect_rows, sort_rows = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    empty_map = np.packbits(np.zeros((32, 32), dtype=bool)).tobytes()
    fail_map = np.packbits(np.ones((32, 32), dtype=bool)).tobytes()
    lot_idx = 0
    for h in range(n_hours):
        for sub in range(2):
            lot_idx += 1
            lot_id = f"L{lot_idx:04d}"
            prod = products[lot_idx % 2]
            sup = suppliers[(lot_idx // 2) % 2]
            d = deps[lot_idx % 3]
            s = scanners[(lot_idx + sub) % 3]
            c = chambers[(lot_idx + 2 * sub) % 4]
            t0 = h + 0.1 * sub
            t_dep, t_litho, t_etch = t0 + 0.3, t0 + 0.6, t0 + 0.95
            lot_hist.append(
                {
                    "lot_id": lot_id,
                    "step": "start",
                    "tool_id": "",
                    "chamber_id": "",
                    "product": prod,
                    "supplier": sup,
                    "track_in_h": t0,
                    "move_out_h": t0,
                    "queue_wait_h": 0.0,
                    "known_at_h": t0,
                }
            )
            lot_hist.append(
                {
                    "lot_id": lot_id,
                    "step": "dep",
                    "tool_id": d,
                    "chamber_id": d,
                    "product": prod,
                    "supplier": sup,
                    "track_in_h": t0,
                    "move_out_h": t_dep,
                    "queue_wait_h": 0.0,
                    "known_at_h": t_dep,
                }
            )
            lot_hist.append(
                {
                    "lot_id": lot_id,
                    "step": "litho",
                    "tool_id": s,
                    "chamber_id": s,
                    "product": prod,
                    "supplier": sup,
                    "track_in_h": t_dep,
                    "move_out_h": t_litho,
                    "queue_wait_h": 0.0,
                    "known_at_h": t_litho,
                }
            )
            lot_hist.append(
                {
                    "lot_id": lot_id,
                    "step": "etch",
                    "tool_id": c.split("-")[0],
                    "chamber_id": c,
                    "product": prod,
                    "supplier": sup,
                    "track_in_h": t_litho,
                    "move_out_h": t_etch,
                    "queue_wait_h": 0.0,
                    "known_at_h": t_etch,
                }
            )
            drift_s = 0.12 if (scanner_drift_on == s and h >= 48) else 0.0
            for slot in (1, 2):
                uid = f"{lot_id}.{slot}"
                cd_true = rng.normal(0.0, 0.008) + drift_s
                y_true = rng.normal(0.0, 0.008)
                litho_rows.append(
                    {
                        "wafer_uid": uid,
                        "lot_id": lot_id,
                        "scanner_id": s,
                        "product": prod,
                        "dose_mj_mean": 25.0 + 10.0 * drift_s + rng.normal(0, 0.1),
                        "end_h": t_litho,
                        "known_at_h": t_litho,
                    }
                )
                sensor_rows.append(
                    {
                        "wafer_uid": uid,
                        "lot_id": lot_id,
                        "slot": slot,
                        "tool_id": c.split("-")[0],
                        "chamber_id": c,
                        "product": prod,
                        "rf_power_w_mean": 500.0 + rng.normal(0, 1.0),
                        "end_h": t_etch,
                        "known_at_h": t_etch,
                    }
                )
                g_film = gauges[(lot_idx + slot) % 2]
                met_rows.append(
                    {
                        "wafer_uid": uid,
                        "lot_id": lot_id,
                        "kind": "film",
                        "metrology_tool_id": g_film,
                        "requested": False,
                        "measured_h": t_dep + 1.0,
                        "mean_um": 0.5 * (1.0 + rng.normal(0, 0.005)),
                        "known_at_h": t_dep + 1.0,
                    }
                )
                if slot == 1:
                    g = gauges[lot_idx % 2]
                    g_bias = 0.10 if (gauge_offset_on == g and h >= 48) else 0.0
                    t_m = t_etch + 1.5
                    met_rows.append(
                        {
                            "wafer_uid": uid,
                            "lot_id": lot_id,
                            "kind": "adi_cd",
                            "metrology_tool_id": g,
                            "requested": False,
                            "measured_h": t_litho + 1.5,
                            "mean_um": 0.045 * (1.0 + cd_true + rng.normal(0, 0.002)),
                            "known_at_h": t_litho + 1.5,
                        }
                    )
                    met_rows.append(
                        {
                            "wafer_uid": uid,
                            "lot_id": lot_id,
                            "kind": "etch_depth",
                            "metrology_tool_id": g,
                            "requested": False,
                            "measured_h": t_m,
                            "mean_um": 40.0
                            * (1.0 + y_true + g_bias + rng.normal(0, 0.002)),
                            "known_at_h": t_m,
                        }
                    )
                    failed = abs(cd_true) > 0.05
                    defect_rows.append(
                        {
                            "wafer_uid": uid,
                            "defect_count": 40 if failed else 2,
                            "map_packed": fail_map if failed else empty_map,
                            "known_at_h": t_etch + 1.0,
                        }
                    )
                failed_sort = abs(cd_true) > 0.05
                sort_rows.append(
                    {
                        "wafer_uid": uid,
                        "lot_id": lot_id,
                        "die_yield": 0.55 if failed_sort else 0.92,
                        "pass": not failed_sort,
                        "known_at_h": t_etch + 20.0,
                    }
                )
    return {
        "lot_history": pd.DataFrame(lot_hist),
        "litho": pd.DataFrame(litho_rows),
        "sensor": pd.DataFrame(sensor_rows),
        "metrology": pd.DataFrame(met_rows),
        "defect": pd.DataFrame(defect_rows),
        "sort": pd.DataFrame(sort_rows),
        "maintenance": pd.DataFrame(
            columns=["tool_id", "chamber_id", "kind", "start_h", "end_h", "known_at_h"]
        ),
    }


def test_litho_line_extraction_and_three_stage_flow_conservation():
    tables = _synthetic_fab_tables(n_hours=60)
    check_tables(tables)
    data = Released(tables)
    refs = fit_refs([data])
    assert refs.has_litho and "prod_a" in refs.product_cd_um
    line = extract_line(data, refs, 60)
    assert set(line.entities["type"]) == {"dep", "litho", "etch", "met"}
    scaler = fit_scaler([line])
    assert "litho" in scaler.centre
    state = estimate_flow(line, 55.0, window_h=48.0)
    expected = state.wafers + state.start_wph * 24
    for kind in ("none", "hold", "reroute", "inspect_repair"):
        plan, _ = action_plan("litho", 0, kind, 4.0, 6.0, 8.0, 3, 4, n_litho=3)
        res = simulate(state, plan, 24, 48)
        assert res.etched.sum() + res.left == pytest.approx(expected, rel=1e-6)


def test_gauge_bias_estimator_attributes_multi_chamber_offset_to_gauge():
    tables = _synthetic_fab_tables(n_hours=90, gauge_offset_on="G0")
    data = Released(tables)
    refs = fit_refs([data.cut(as_of_h=45.0)])
    biases = estimate_gauge_bias(data, refs, as_of_h=88.0, window_h=36.0)
    assert "G0" in biases and "G1" not in biases
    assert biases["G0"]["bias_dev"] == pytest.approx(0.10, abs=0.025)
    assert biases["G0"]["n_upstream"] >= 2
    cleaned = debias_metrology(data.cut(as_of_h=88.0), biases)
    assert estimate_gauge_bias(cleaned, refs, as_of_h=88.0, window_h=36.0) == {}
    lost_none = gauge_wafers_lost(biases, "G0", "none", 4.0, 144.0, 8.0, spec_thr=0.04)
    lost_insp = gauge_wafers_lost(
        biases, "G0", "inspect_repair", 4.0, 144.0, 8.0, spec_thr=0.04
    )
    assert lost_none - lost_insp > 20.0
    assert (
        gauge_wafers_lost(biases, "G1", "none", 4.0, 144.0, 8.0, spec_thr=0.04) == 0.0
    )


@pytest.mark.slow
def test_wm2_online_scanner_drift_and_gauge_offset_end_to_end():
    tiny = WM2Config(
        window_h=48, rollout_h=24, lookback_h=48, batch=8, steps=25, lr=1e-2
    )
    online = OnlineConfig(
        first_refit_h=24.0,
        refit_every_h=24.0,
        steps_per_refit=25,
        cold_steps=35,
        members=3,
        min_filter_h=12,
        min_rollout_h=12,
        min_ref_values=5,
    )
    fab = FabConstants(
        clean_h=6.0,
        repair_h=8.0,
        horizon_h=48.0,
        max_drain_h=48.0,
        min_sorted_lots=500,
        depth_link={"prod_a": 0.04, "prod_b": 0.04},
        cd_link={"prod_a": 0.04, "prod_b": 0.04},
    )
    # 1. Scanner drift on S0: positive wafers_at_risk on S0, near-zero on healthy S1/S2
    s_tables = _synthetic_fab_tables(n_hours=100, scanner_drift_on="S0")
    wm2_s = WM2Online(fab, tiny, online)
    for t in (24.0, 48.0, 72.0, 96.0):
        wm2_s.update(s_tables, t)
    assert wm2_s.fitted(98.0)
    risk_s0 = wm2_s.wafers_at_risk(s_tables, 98.0, "S0", "scanner", 2.0)
    risk_s1 = wm2_s.wafers_at_risk(s_tables, 98.0, "S1", "scanner", 2.0)
    assert risk_s0 > 0.5 and risk_s1 < 0.2 and risk_s0 > 3.0 * max(risk_s1, 0.1), (
        risk_s0,
        risk_s1,
    )
    diag = wm2_s.inspect_entity(s_tables, 98.0, "S0", "scanner", 2.0)
    assert (
        diag["covered"]
        and diag["blame"]["litho"] > 0.5
        and diag["reroute_12h_saved"] > 0.0
    )

    # 2. Gauge offset on G0: G0 gets positive risk, innocent chambers are not inflated
    g_tables = _synthetic_fab_tables(n_hours=90, gauge_offset_on="G0")
    wm2_g = WM2Online(fab, tiny, online)
    for t in (24.0, 48.0, 72.0):
        wm2_g.update(g_tables, t)
    risk_g0 = wm2_g.wafers_at_risk(g_tables, 88.0, "G0", "metrology_tool", 4.0)
    risk_g1 = wm2_g.wafers_at_risk(g_tables, 88.0, "G1", "metrology_tool", 4.0)
    c_risks = [
        wm2_g.wafers_at_risk(g_tables, 88.0, c, "etch_chamber", 2.0)
        for c in ("T0-chamber-A", "T0-chamber-B", "T1-chamber-A", "T1-chamber-B")
    ]
    assert risk_g0 > 10.0 and risk_g1 == 0.0
    assert max(c_risks) < risk_g0 * 0.25, (c_risks, risk_g0)
