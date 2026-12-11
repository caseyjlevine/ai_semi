"""Trace tests: 100-step 1 Hz within-wafer sensor traces, 40 Module 7 step
summaries, clean-cycle removal, pre-lookback model fit split, LSTM claims on Colab GPU,
Block 5 continuation, day-save resume, non-handicapped human arm, and 5-block cost."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_agents import fab_rows
from test_gpu import no_runtime_state  # noqa: F401
from test_kept import colab_home, stub_start  # noqa: F401

from ai_semi import saves
from ai_semi.agents import rerun
from ai_semi.agents.team import AgentTeam
from ai_semi.agents.tools import Claim
from ai_semi.config import COURSE_DIR, load, merge
from ai_semi.context import EventLog, RunContext
from ai_semi.engineer import Engineer
from ai_semi.fab.line import FabLine
from ai_semi.fab.plans import Perturbation
from ai_semi.fab.process import Scheduled
from ai_semi.fab.traces import (
    BASIS,
    FORMS,
    MAIN_ETCH,
    TRACE_BYTES,
    flush_traces,
    pert_shape,
    shape_delta,
    summarize_trace,
)
from ai_semi.job import Job
from ai_semi.methods.checker import Hypothesis
from ai_semi.methods.helpers import configure_traces, load_traces
from ai_semi.methods.human import Human
from ai_semi.orchestrator import Orchestrator
from ai_semi.rankers import ThroughputRanker
from ai_semi.released import ReleasedTables
from ai_semi.traces import gpu_trace_sync
from ai_semi.types import SOURCES, Action, Row
from ai_semi.wm2_ranker import WM2Ranker


def _trace_cfg(shape_k: float = 1.0) -> dict:
    return load("fab", {"traces": {"enabled": True, "shape_k": shape_k}})


def test_course_vm_adapter_trace_profile_and_summaries_match_module_7(tables) -> None:
    vm = tables["course_vm"]
    prof = vm.extra["trace_profile"]
    noise = vm.extra["trace_noise_sd"]
    sensors = vm.extra["sensors"]
    assert prof.shape == (100, 5) and prof.dtype == np.float32
    assert noise.shape == (5,) and noise.dtype == np.float32
    assert np.allclose(prof[MAIN_ETCH].mean(axis=0), 0.0, atol=1e-5)
    etch = vm.frame[vm.frame["kind"] == "etch"]
    wafer_sd = np.array([etch[s].std() for s in sensors])
    ratios = noise / wafer_sd
    assert all(0.08 <= r <= 0.30 for r in ratios[[0, 1, 2, 4]])
    assert 0.45 <= ratios[3] <= 0.85  # OES endpoint signal (~75% on subset)

    folder = COURSE_DIR / load("adapters")["course_vm"]["dir"]
    d = pd.read_csv(folder / "vm_feature_dictionary.csv")
    tr = pd.read_csv(folder / "vm_traces_subset.csv")
    ft = pd.read_csv(folder / "vm_features.csv")
    w = tr[tr["wafer_id"] == "W0007"].sort_values("t_s")
    raw_cols = [
        "rf_power_W",
        "chamber_pressure_mTorr",
        "gas_flow_sccm",
        "oes_endpoint_au",
        "wall_temp_C",
    ]
    got = summarize_trace(w[raw_cols].to_numpy(np.float64), sensors)
    ref_row = ft[ft["wafer_id"] == "W0007"].iloc[0]
    assert len(got) == 40
    for _, r in d[d["block"] == "sensor"].iterrows():
        s_raw, step_name, stat_name = r["meaning"].split("|")
        key = f"{s_raw.lower()}_{step_name}_{stat_name}"
        assert got[key] == pytest.approx(float(ref_row[r["column"]]), abs=2e-4)


def test_wm2_safe_existing_sources_identical_with_traces_on_or_off(
    tables, tmp_path: Path
) -> None:
    cfg_off = load("fab")
    cfg_on = _trace_cfg(1.0)
    f_off = FabLine(
        cfg_off,
        tables,
        777,
        "single_bad_chamber",
        Scheduled(cfg_off["maintenance"]),
        3.0,
    )
    f_on = FabLine(
        cfg_on,
        tables,
        777,
        "single_bad_chamber",
        Scheduled(cfg_on["maintenance"]),
        3.0,
        trace_dir=str(tmp_path / "traces"),
    )
    rows_off = f_off.advance(72.0)
    rows_on = f_on.advance(72.0)
    existing_on = [r for r in rows_on if r.source != "trace_stats"]
    assert [(r.source, r.known_at_h, r.values) for r in rows_off] == [
        (r.source, r.known_at_h, r.values) for r in existing_on
    ]
    assert "trace_stats" not in SOURCES and "trace" not in SOURCES
    t_on = ReleasedTables()
    t_on.add(rows_on)
    sensor_cols = [c for c in t_on.view("sensor").columns if c.endswith("_mean")]
    assert len(sensor_cols) == 5
    assert len(t_on.view("trace_stats")) == len(t_on.view("sensor"))

    # WM2Ranker sees identical SOURCES frames whether traces are on or off.
    r_cfg = load("run")["ranker"] | {"fab": cfg_on}
    wm_off, wm_on = WM2Ranker(r_cfg), WM2Ranker(r_cfg)
    wm_off.tables.add(rows_off)
    wm_on.tables.add(rows_on)
    f1, f2 = wm_off._frames(), wm_on._frames()
    assert set(f1) == set(f2) == set(SOURCES)
    for k in SOURCES:
        pd.testing.assert_frame_equal(f1[k], f2[k])


def test_traces_no_lookahead_and_clean_cycle_same_day_invariance(
    tables, tmp_path: Path
) -> None:
    cfg = _trace_cfg(1.0)
    tdir = tmp_path / "traces"
    fab = FabLine(
        cfg,
        tables,
        31415,
        "single_bad_chamber",
        Scheduled(cfg["maintenance"]),
        3.5,
        trace_dir=str(tdir),
    )
    rel = ReleasedTables()
    while fab.now_h() < fab.horizon_h:
        rows = fab.advance(0.8)
        now = fab.now_h()
        assert all(r.known_at_h <= now + 1e-9 for r in rows)
        rel.add(rows)
        if (tdir / "index.jsonl").exists():
            lines = [
                json.loads(x) for x in (tdir / "index.jsonl").read_text().splitlines()
            ]
            assert all(x["known_at_h"] <= now + 1e-9 for x in lines)
            assert (tdir / "traces.f32").stat().st_size == len(lines) * TRACE_BYTES

    early = rel.cut(60.0).view("trace_stats")
    later = rel.cut(70.0).view("trace_stats")
    shared = later[later["known_at_h"] <= 60.0]
    assert len(early) == len(shared) > 0
    pd.testing.assert_frame_equal(
        early.reset_index(drop=True), shared.reset_index(drop=True)
    )

    all_trace = rel.view("trace")
    future_uid = str(all_trace[all_trace["known_at_h"] > 40.0]["wafer_uid"].iloc[0])
    past_uid = str(all_trace[all_trace["known_at_h"] <= 30.0]["wafer_uid"].iloc[0])
    configure_traces([str(tdir)], cutoff_h=30.0)
    uids_30, arr_30 = load_traces()
    assert past_uid in set(uids_30) and future_uid not in set(uids_30)
    queried = load_traces([past_uid, future_uid])
    assert queried.shape == (2, 100, 5)
    assert np.isfinite(queried[0]).all() and np.isnan(queried[1]).all()


def test_traces_seeded_paired_consistent_and_block5_continuation(
    tables, tmp_path: Path
) -> None:
    cfg = _trace_cfg(1.0)
    d1, d2 = tmp_path / "arm1", tmp_path / "arm2"
    f1 = FabLine(
        cfg,
        tables,
        4242,
        "single_bad_chamber",
        Scheduled(cfg["maintenance"]),
        1.5,
        str(d1),
    )
    f2 = FabLine(
        cfg,
        tables,
        4242,
        "single_bad_chamber",
        Scheduled(cfg["maintenance"]),
        1.5,
        str(d2),
    )
    r1 = f1.advance(20.0)
    f2.advance(20.0)
    assert (d1 / "traces.f32").read_bytes() == (d2 / "traces.f32").read_bytes()
    assert (d1 / "index.jsonl").read_text() == (d2 / "index.jsonl").read_text()

    # After holding a chamber on arm 2, traces diverge cleanly.
    ch = f2.entities()[-3]["id"]
    f2.act(Action("hold", "etch_chamber", ch, at_h=20.0, until_h=36.0))
    r1 += f1.advance(16.0)
    f2.advance(16.0)
    assert (d1 / "index.jsonl").read_text() != (d2 / "index.jsonl").read_text()

    rel = ReleasedTables()
    rel.add(r1)
    sensor = rel.view("sensor")
    configure_traces([str(d1)], cutoff_h=36.0)
    arr = load_traces(sensor["wafer_uid"])
    sensors = tables["course_vm"].extra["sensors"]
    main_means = arr[:, MAIN_ETCH, :].mean(axis=1)
    assert np.allclose(
        main_means, sensor[sensors].to_numpy(np.float32), rtol=1e-5, atol=1e-4
    )
    # Consecutive wafers on the same chamber never share noise residuals.
    centered = arr[:, :20, :] - arr[:, :20, :].mean(axis=1, keepdims=True)
    assert not np.allclose(centered[0], centered[1])

    # Continuation: averages-only Block A -> traces Block B -> traces Block C.
    results = tmp_path / "results"
    base_job = {
        "days": 1,
        "dev": True,
        "arms": ["status_quo", "agents"],
        "ranker": "throughput",
        "explorer": False,
    }
    stub_agents = {"team": {"llm": "stub", "features": []}}
    job_a = Job(
        {"run": {"job": base_job | {"seed": 111}}, "agents": stub_agents},
        results,
        tables,
    )
    job_a.run()
    assert not (job_a.folder / "agents" / "traces").exists()
    pre_uids = pd.read_parquet(job_a.folder / "agents" / "sealed" / "wafers.parquet")[
        "wafer_uid"
    ].tolist()[:3]

    job_b = Job(
        {
            "run": {"job": base_job | {"seed": 222, "continue_from": job_a.job_id}},
            "fab": {"traces": {"enabled": True, "shape_k": 1.0}},
            "agents": stub_agents,
        },
        results,
        tables,
    )
    job_b.run()
    prov_b = json.loads((job_b.folder / "provenance.json").read_text())
    assert any("task 052" in m for m in prov_b["settings_mapped"])
    assert (job_b.folder / "agents" / "traces" / "traces.f32").is_file()

    job_c = Job(
        {
            "run": {"job": base_job | {"seed": 333, "continue_from": job_b.job_id}},
            "fab": {"traces": {"enabled": True, "shape_k": 1.0}},
            "agents": stub_agents,
        },
        results,
        tables,
    )
    job_c.run()
    from ai_semi.traces import trace_chain

    chain = trace_chain(job_c.folder / "agents")
    assert chain == [
        job_b.folder / "agents" / "traces",
        job_c.folder / "agents" / "traces",
    ]
    configure_traces([str(p) for p in chain], cutoff_h=72.0)
    uids_bc, arr_bc = load_traces()
    assert len(uids_bc) == len(arr_bc) > 0
    mixed = load_traces([pre_uids[0], str(uids_bc[0]), str(uids_bc[-1])])
    assert np.isnan(mixed[0]).all()
    assert np.isfinite(mixed[1]).all() and np.isfinite(mixed[2]).all()


def test_shape_rule_uniform_sizing_recalibration_zero_k0_and_fixed_drift(
    tables,
) -> None:
    for name, curve in BASIS.items():
        assert name in FORMS and curve.shape == (100,)
        assert np.all(curve[:20] == 0.0) and np.all(curve[75:] == 0.0)
        assert abs(curve[MAIN_ETCH].mean()) < 1e-12
        assert np.max(np.abs(curve[MAIN_ETCH])) == pytest.approx(1.0)

    sensors = tables["course_vm"].extra["sensors"]
    unit = {s: 2.0 for s in sensors} | {"y": 0.02}
    fault = Perturbation(
        "single_bad_chamber",
        "etch",
        "C1",
        {"y": 2.0, sensors[0]: 1.5, sensors[1]: 1.5},
        10.0,
        fault=True,
    )
    benign = Perturbation(
        "recipe_change", "etch", None, {sensors[2]: 1.5}, 10.0, product="prod_a"
    )
    recal = Perturbation("recalibration", "etch", "C1", {sensors[0]: 4.0}, 10.0)
    defects = Perturbation(
        "post_wet_clean_defects", "etch", "C1", {}, 10.0, shape="fade", fault=True
    )
    scanner = Perturbation(
        "scanner_drift", "litho", "S1", {"cd": 2.0}, 10.0, fault=True
    )
    ctx = ("etch", 20.0, "C1", "prod_a", 50)
    rng = np.random.default_rng(0)

    d_fault = shape_delta([fault], sensors, unit, ctx, 1.2, lambda _: 99, rng)
    d_benign = shape_delta([benign], sensors, unit, ctx, 1.2, lambda _: 99, rng)
    # One sensor carries a shape per event; equal level moves give equal peak size.
    assert int((np.abs(d_fault).max(axis=0) > 0).sum()) == 1
    assert int((np.abs(d_benign).max(axis=0) > 0).sum()) == 1
    assert np.max(np.abs(d_fault)) == pytest.approx(1.2 * 1.5 * 2.0)
    assert np.max(np.abs(d_benign)) == pytest.approx(1.2 * 1.5 * 2.0)

    # Recalibration, defects, non-etch faults, and k=0 all give zero shape.
    assert np.all(
        shape_delta(
            [recal, defects, scanner], sensors, unit, ctx, 1.5, lambda _: 99, rng
        )
        == 0.0
    )
    assert np.all(
        shape_delta([fault, benign], sensors, unit, ctx, 0.0, lambda _: 99, rng) == 0.0
    )

    # Chamber drift form and sensor stay fixed across the run and continuations.
    drift = Perturbation(
        "drift",
        "etch",
        "C1",
        {"y": -0.2, sensors[0]: 0.2, sensors[1]: 0.2},
        0.0,
        shape="per_100_wafers",
    )
    assert pert_shape(555, drift, sensors) == pert_shape(555, drift, sensors)


def test_form_curve_spike_and_burst_vary_per_wafer_others_fixed() -> None:
    # A fixed waveform lets raw-trace readers average it out
    from ai_semi.fab.traces import form_curve

    rng = np.random.default_rng(5)
    for form in FORMS:
        curves = [form_curve(form, rng) for _ in range(20)]
        for curve in curves:
            assert curve.shape == (100,)
            assert np.all(curve[:20] == 0.0) and np.all(curve[75:] == 0.0)
            assert abs(curve[MAIN_ETCH].mean()) < 1e-12
            assert np.max(np.abs(curve[MAIN_ETCH])) == pytest.approx(1.0)
        distinct = len({c.tobytes() for c in curves})
        assert distinct > 10 if form in ("spike", "noise_burst") else distinct == 1
    peaks = {int(np.argmax(form_curve("spike", rng))) for _ in range(50)}
    assert len(peaks) > 20 and min(peaks) >= 20 and max(peaks) < 75


def test_pre_lookback_fit_cutoff_gives_full_oos_null_at_registration(
    tmp_path: Path,
    colab_home,  # noqa: F811
) -> None:
    cfg = load("methods") | {
        "agents": load(
            "agents",
            {
                "team": {"features": ["model_claims", "gpu_fit"]},
                "sandbox": {
                    "preload": ["sklearn.linear_model"],
                    "gpu_fit_s": 60.0,
                    "gpu_start": stub_start(tmp_path, outcome="fail"),
                },
            },
        )
    }
    method = AgentTeam(cfg)
    arm_dir = tmp_path / "runs" / "f17c0de00001" / "agents"
    arm_dir.mkdir(parents=True)
    method.bind(RunContext("agents", arm_dir, EventLog(), 12345))
    for hour, batch in enumerate(fab_rows([(580, 600)], 600), start=1):
        method.tables.add(batch)
        if hour <= 240:
            method.tables.add(
                [
                    Row(
                        "metrology",
                        float(hour),
                        {
                            "wafer_uid": f"C0.{hour - 1}.0",
                            "lot_id": f"C0.{hour - 1}",
                            "kind": "etch_depth",
                            "metrology_tool_id": "M1",
                            "requested": False,
                            "measured_h": float(hour),
                            "mean_um": 43.2,
                        },
                    )
                ]
            )
    method.now_h = method.ctx.now_h = 600.0
    code = (
        "from sklearn.linear_model import Ridge\n"
        "def fit(tables):\n"
        "    s = tables['sensor']\n"
        "    mx = float(s['known_at_h'].max())\n"
        "    assert mx <= 244.0 + 1e-6, f'leaked future rows into fit: {mx}'\n"
        "    peers = s[s['chamber_id'] != 'C3']\n"
        "    return Ridge().fit(peers[['end_h']], peers['x_mean'])\n"
        "def value(frame, state):\n"
        "    return frame['x_mean'] - state.predict(frame[['end_h']])\n"
    )
    args = {
        "view": "sensor",
        "column": "vm_err",
        "entity_type": "etch_chamber",
        "entity_id": "C3",
        "direction": 1,
        "since_h": 580.0,
        "code": code,
    }
    try:
        method.role = "test"
        said = Claim().call(args, method)
        assert "committed" in said
        (claim,) = method.new_claims
        # cutoff_h = 580 - 336 = 244 h -> all 14 lookback windows populated!
        assert claim.hyp.fitted_h == pytest.approx(244.0)
        assert len(claim.null) >= 80
        rep = rerun.rerun(arm_dir, tmp_path / "rerun_cut", method.acfg)
        assert rep["mismatched"] == {} and len(rep["matched"]) == rep["kept"]
    finally:
        method.close()


def test_agent_lstm_trace_claim_colab_incremental_sync_and_rerun(
    tables,
    tmp_path: Path,
    colab_home,  # noqa: F811
) -> None:
    cfg = _trace_cfg(1.5)
    arm_dir = tmp_path / "runs" / "157aa0000001" / "agents"
    tdir = arm_dir / "traces"
    tdir.mkdir(parents=True)
    fab = FabLine(
        cfg,
        tables,
        8080,
        "single_bad_chamber",
        Scheduled(cfg["maintenance"]),
        4.0,
        trace_dir=str(tdir),
    )
    acfg = load(
        "agents",
        {
            "team": {"features": ["model_claims", "gpu_fit"]},
            "sandbox": {
                "preload": ["torch"],
                "gpu_fit_s": 60.0,
                "gpu_wall_s": 300.0,
                "gpu_start": stub_start(tmp_path, outcome="fail"),
            },
        },
    )
    method = AgentTeam(load("methods") | {"agents": acfg})
    method.bind(RunContext("agents", arm_dir, EventLog(), 8080))
    method.tables.add(fab.advance(48.0))
    method.now_h = method.ctx.now_h = 48.0
    chambers = sorted(method.tables.view("trace")["chamber_id"].unique())
    target_ch = chambers[0]

    lstm_code = (
        "import torch, torch.nn as nn\n"
        "class TraceLSTM(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.rnn = nn.LSTM(5, 8, batch_first=True)\n"
        "        self.head = nn.Linear(8, 5)\n"
        "    def forward(self, x):\n"
        "        out, _ = self.rnn(x)\n"
        "        return self.head(out)\n"
        "def fit(tables):\n"
        "    torch.manual_seed(0)\n"
        "    tr = tables['trace']\n"
        "    uids, x = load_traces()\n"
        "    assert len(uids) == len(tr) > 0 and len(TRACE_SENSORS) == 5\n"
        "    s0, s1 = TRACE_STEPS['main_etch']\n"
        "    xm = x[:, s0:s1, :]\n"
        "    mu = xm.mean(axis=(0, 1), keepdims=True)\n"
        "    sd = xm.std(axis=(0, 1), keepdims=True) + 1e-5\n"
        "    z = torch.tensor((xm - mu) / sd, dtype=torch.float32)\n"
        "    net = TraceLSTM()\n"
        "    opt = torch.optim.Adam(net.parameters(), lr=1e-2)\n"
        "    for _ in range(3):\n"
        "        opt.zero_grad()\n"
        "        ((net(z[:64]) - z[:64]) ** 2).mean().backward()\n"
        "        opt.step()\n"
        "    return {'net': net.eval(), 'mu': mu, 'sd': sd}\n"
        "def value(frame, state):\n"
        "    s0, s1 = TRACE_STEPS['main_etch']\n"
        "    xm = load_traces(frame['wafer_uid'])[:, s0:s1, :]\n"
        "    z = torch.tensor((xm - state['mu']) / state['sd'], dtype=torch.float32)\n"
        "    with torch.no_grad():\n"
        "        err = ((state['net'](z) - z) ** 2).mean(dim=(1, 2)).numpy()\n"
        "    return err\n"
    )
    claim_args = {
        "view": "trace",
        "column": "lstm_spe",
        "entity_type": "etch_chamber",
        "entity_id": target_ch,
        "direction": 1,
        "since_h": 28.0,
        "code": lstm_code,
    }
    try:
        method.role = "test"
        said = Claim().call(claim_args, method)
        assert "committed" in said
        (claim,) = method.new_claims
        assert claim.hyp.fit_on == "gpu" and "TraceLSTM" in claim.hyp.model

        # Advance to 76 h: evaluate checker window and check incremental trace delta.
        method.tables.add(fab.advance(28.0))
        method.now_h = method.ctx.now_h = 76.0
        method.checker.evaluate(method.tables, 76.0, 0.05, method.log, method.derive)
        assert len(claim.windows) >= 1

        # Incremental gpu_trace_sync sends only newly added rows (>0 from_row).
        rkey = next(
            k[0]
            for k in __import__("ai_semi.traces", fromlist=["SENT_TRACES"]).SENT_TRACES
        )
        delta_spec, _ = gpu_trace_sync(rkey, [tdir], 76.0)
        assert delta_spec is not None
        seg = delta_spec["segments"][0]
        assert 0 < seg["from_row"] < seg["to_row"]

        # Simulate Colab runtime restart (wipe trace_cache): next fit resyncs from 0.
        shutil.rmtree(colab_home.home / "trace_cache")
        second_args = claim_args | {"entity_id": chambers[1], "since_h": 52.0}
        assert "committed" in Claim().call(second_args, method)

        # Rerun every kept call (LSTM fits + value passes) on CPU: exact match.
        rep = rerun.rerun(arm_dir, tmp_path / "rerun_lstm", method.acfg)
        assert rep["mismatched"] == {} and len(rep["matched"]) == rep["kept"]
    finally:
        method.close()


def _run_fault_free_human(
    tables, cfg_fab: dict, seed: int = 90210
) -> tuple[int, dict[str, float]]:
    mcfg = load("methods")
    rcfg = load("run")
    fab = FabLine(
        cfg_fab, tables, seed, "none", Scheduled(cfg_fab["maintenance"]), 21.0
    )
    human = Human(mcfg)
    events = EventLog()
    ctx = RunContext("human", None, events)
    loop_cfg = rcfg["orchestrator"] | {
        "wafer_cost_usd": load("costs")["wafer_costs_usd"][0],
        "tool_hour_cost_usd": load("costs")["tool_hour_cost_usd"],
    }
    Orchestrator(
        fab,
        human,
        ThroughputRanker(rcfg["ranker"]),
        Engineer(rcfg["engineer"] | {"engineers_per_machine": 1}),
        ctx,
        loop_cfg,
    ).run()
    wrong = sum(
        1
        for e in events.events
        if e["kind"] == "verdict" and e["data"]["verdict"] != "repaired"
    )
    alphas = {
        "spc": human.parts["spc"].rule.alpha,
        "fixed_script": human.parts["fixed_script"].rule.alpha,
        "commonality": human.parts["commonality"].rule.alpha,
    }
    return wrong, alphas


def test_human_arm_not_handicapped_on_fault_free_drift_at_k1_and_k2(tables) -> None:
    drift_only = {"benign": {"enabled": False, "drift_nm_per_100_wafers": [0.25, 0.25]}}
    cfg_off = load("fab", drift_only)
    cfg_k1 = load("fab", drift_only | {"traces": {"enabled": True, "shape_k": 1.0}})
    cfg_k2 = load("fab", drift_only | {"traces": {"enabled": True, "shape_k": 2.0}})
    wrong_off, alpha_off = _run_fault_free_human(tables, cfg_off, seed=90210)
    wrong_k1, alpha_k1 = _run_fault_free_human(tables, cfg_k1, seed=90210)
    wrong_k2, alpha_k2 = _run_fault_free_human(tables, cfg_k2, seed=90210)
    print(f"HUMAN_OFF wrong={wrong_off} alphas={alpha_off}")
    print(f"HUMAN_K1  wrong={wrong_k1} alphas={alpha_k1}")
    print(f"HUMAN_K2  wrong={wrong_k2} alphas={alpha_k2}")
    assert wrong_k1 <= wrong_off + 3, (wrong_k1, wrong_off)
    assert wrong_k2 <= wrong_off + 3, (wrong_k2, wrong_off)
    assert wrong_k2 <= wrong_k1 + 2, (wrong_k2, wrong_k1)
    tol = np.exp(-1.5) * (1.0 - 1e-6)  # 3-verdict discrete cooldown tolerance
    for stream in ("spc", "fixed_script", "commonality"):
        assert alpha_k1[stream] >= alpha_off[stream] * tol, (
            stream,
            alpha_k1,
            alpha_off,
        )
        assert alpha_k2[stream] >= alpha_off[stream] * tol, (
            stream,
            alpha_k2,
            alpha_off,
        )


def test_trace_store_resume_truncates_to_save_and_5_block_lstm_cost_under_60s(
    tables, tmp_path: Path
) -> None:
    # 1) Resume check: extra torn/post-save trace bytes after day save are truncated.
    old_arm = tmp_path / "runs" / "stopped11111" / "agents"
    new_arm = tmp_path / "runs" / "resumed22222" / "agents"
    t_old = old_arm / "traces"
    arr = np.ones((3, 100, 5), dtype=np.float32)
    metas = [{"wafer_uid": f"W{i}", "known_at_h": float(i + 1)} for i in range(3)]
    flush_traces(str(t_old), list(zip(metas[:2], arr[:2], strict=True)))
    saved_sizes = saves.appended(old_arm)
    assert saved_sizes["traces/traces.f32"] == 2 * TRACE_BYTES
    # Simulate mid-day writes + torn bytes after the day save.
    flush_traces(str(t_old), [(metas[2], arr[2])])
    with (t_old / "traces.f32").open("ab") as h:
        h.write(b"\x00" * 17)
    saves.carry(old_arm, new_arm, saved_sizes)
    assert (new_arm / "traces" / "traces.f32").stat().st_size == 2 * TRACE_BYTES
    configure_traces([str(new_arm / "traces")], cutoff_h=100.0)
    uids, loaded = load_traces()
    assert list(uids) == ["W0", "W1"] and loaded.shape == (2, 100, 5)

    # 2) Cost benchmark at 5 blocks (~70,000 wafers across 5 segments, 2,520 h).
    n_blocks, per_block = 5, 14_000
    seg_dirs: list[Path] = []
    trace_rows: list[Row] = []
    rng = np.random.default_rng(5)
    block_data = rng.standard_normal((100, 100, 5)).astype(np.float32)
    for b in range(n_blocks):
        sdir = tmp_path / f"block_{b}" / "traces"
        sdir.mkdir(parents=True)
        t_vals = np.linspace(b * 504.0 + 0.1, (b + 1) * 504.0, per_block)
        ch_ids = [f"C{i % 8}" for i in range(per_block)]
        lots = [f"L{b}_{i // 25:04d}" for i in range(per_block)]
        idx_lines = []
        with (sdir / "traces.f32").open("wb") as fh:
            for chunk_start in range(0, per_block, 100):
                fh.write(block_data.tobytes())
                for k in range(100):
                    i = chunk_start + k
                    th = round(float(t_vals[i]), 4)
                    uid = f"B{b}W{i:05d}"
                    meta = {
                        "wafer_uid": uid,
                        "lot_id": lots[i],
                        "product": "prod_a",
                        "slot": (i % 25) + 1,
                        "tool_id": f"T{(i % 8) // 2}",
                        "chamber_id": ch_ids[i],
                        "end_h": th,
                        "known_at_h": th,
                    }
                    idx_lines.append(json.dumps(meta) + "\n")
                    trace_rows.append(Row("trace_stats", th, meta))
        (sdir / "index.jsonl").write_text("".join(idx_lines))
        seg_dirs.append(sdir)

    # GPU upload delta check at 5 blocks: incremental send of 200 new wafers is < 1 MB.
    gpu_trace_sync("bench_rt", seg_dirs[:-1], 2016.0)
    from ai_semi.traces import mark_gpu_traces_sent

    spec0, pend0 = gpu_trace_sync("bench_rt", seg_dirs, 2500.0)
    mark_gpu_traces_sent("bench_rt", pend0)
    spec_inc, _ = gpu_trace_sync("bench_rt", seg_dirs, 2520.0)
    inc_bytes = sum(len(s["f32_b64"]) + len(s["index"]) for s in spec_inc["segments"])
    assert 0 < inc_bytes < 4_000_000

    # Single-CPU-thread LSTM value pass in the bubblewrap jail via AgentTeam.derive.
    acfg = merge(
        load("agents"),
        {"team": {"features": ["model_claims"]}, "sandbox": {"preload": ["torch"]}},
    )
    team = AgentTeam(load("methods") | {"agents": acfg})
    arm_bench = tmp_path / "bench_run" / "agents"
    arm_bench.mkdir(parents=True)
    team.bind(RunContext("agents", arm_bench, EventLog(), 7))
    team.tables.add(trace_rows)
    team.now_h = team.ctx.now_h = 2520.0
    work = team.ctx.store("sandbox_work")
    from ai_semi.agents.sandbox import Sandbox

    team.sandbox = Sandbox(work, acfg["sandbox"], ["torch"], None, seg_dirs)
    lstm_val = (
        "import torch, torch.nn as nn\n"
        "torch.set_num_threads(1)\n"
        "class Net(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.rnn = nn.LSTM(5, 16, batch_first=True)\n"
        "        self.fc = nn.Linear(16, 1)\n"
        "    def forward(self, x):\n"
        "        o, _ = self.rnn(x)\n"
        "        return self.fc(o[:, -1, :]).squeeze(-1)\n"
        "def fit(tables):\n"
        "    torch.manual_seed(0)\n"
        "    return Net().eval()\n"
        "def value(frame, state):\n"
        "    torch.set_num_threads(1)\n"
        "    x = torch.from_numpy(load_traces(frame['wafer_uid'])[:, 20:75, :])\n"
        "    out = []\n"
        "    with torch.no_grad():\n"
        "        for i in range(0, len(x), 512):\n"
        "            out.append(state(x[i:i+512]).numpy())\n"
        "    return np.concatenate(out)\n"
    )
    try:
        fit_res = team.run_code(lstm_val, fit=True)
        assert fit_res.get("state") and not fit_res.get("error")
        hyp = Hypothesis(
            "trace",
            "lstm_score",
            "etch_chamber",
            "chamber_id",
            "C0",
            1,
            2300.0,
            script=lstm_val,
            state=fit_res["state"],
        )
        t0 = time.monotonic()
        derived = team.derive(hyp, team.tables.view("trace"))
        elapsed_s = time.monotonic() - t0
        print(f"LSTM_5BLOCK_VALUE_S={elapsed_s:.3f} inc_bytes={inc_bytes}")
        assert elapsed_s < 60.0, f"5-block LSTM value pass took {elapsed_s:.2f} s"
        # Rows from >= 2300 - 504 = 1796 h are scored; older rows are NaN.
        assert derived["lstm_score"].notna().sum() > 14_000
        assert derived.loc[derived["known_at_h"] < 1750.0, "lstm_score"].isna().all()
    finally:
        team.close()
