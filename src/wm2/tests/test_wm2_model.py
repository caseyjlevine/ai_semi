"""WM2 model: inputs as known (through the model), permutation, flow, training."""

from __future__ import annotations

import copy
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from wm2_fixtures import episode as fixture_episode

from wm2.tables import Released
from wm2.wm2_data import (
    LOT_TARGETS,
    extract_line,
    fit_refs,
    fit_scaler,
)
from wm2.wm2_events import MODEL_TYPES, build_tensors, input_sizes
from wm2.wm2_flow import FlowPlan, FlowState, action_plan, simulate
from wm2.wm2_model import (
    WM2Config,
    build_net,
    cutoff_bounds,
    make_sample,
    train_member,
)
from wm2.wm2_predict import (
    WM2Predictor,
    depth_fail_prob,
    depth_fail_thresholds,
)

DAYS = 21
T_H = 400.0
SMALL = WM2Config(window_h=96, rollout_h=48, lookback_h=48, batch=2, steps=3,
                  val_every=1, val_windows=1, members=2)  # fmt: skip


@pytest.fixture(scope="module")
def world():
    data = [
        fixture_episode(7301, "single_bad_chamber", DAYS),
        fixture_episode(7302, "none", DAYS),
    ]
    refs = fit_refs(data)
    lines = [extract_line(d, refs, DAYS * 24) for d in data]
    scaler = fit_scaler(lines)
    tensors = [build_tensors(line, scaler) for line in lines]
    j = LOT_TARGETS.index("depth_dev")
    depth_scale = (scaler.centre["lots"][j], scaler.spread["lots"][j])
    return {"lines": lines, "scaler": scaler, "tensors": tensors, "depth": depth_scale}


def _member(tensors, seed: int = 0) -> dict:
    import torch

    torch.manual_seed(seed)
    net = build_net(input_sizes(tensors), len(tensors.products), len(tensors.suppliers),
                    SMALL)  # fmt: skip
    return {
        "state_dict": net.state_dict(),
        "config": SMALL.__dict__,
        "sizes": input_sizes(tensors),
        "n_products": len(tensors.products),
        "n_suppliers": len(tensors.suppliers),
    }


def _scramble_after(line, t_h: float, seed: int = 0):
    """A copy of the episode with every value known after ``t_h`` replaced."""
    rng = np.random.default_rng(seed)
    out = copy.deepcopy(line)
    for rows in out.rows.values():
        late = rows.known_h > t_h
        rows.value[late] = rng.normal(5.0, 3.0, late.sum())
    for target in LOT_TARGETS:
        late = out.lots[f"{target}_known_h"] > t_h
        out.lots.loc[late, target] = rng.uniform(0, 1, late.sum())
    return out


def test_build_tensors_rows_enter_at_their_known_hour(world):
    line, scaler = world["lines"][0], world["scaler"]
    original = build_tensors(line, scaler)
    changed = build_tensors(_scramble_after(line, T_H), scaler)
    cut = int(T_H)
    for kind in MODEL_TYPES:
        np.testing.assert_array_equal(
            original.events[kind][:cut], changed.events[kind][:cut]
        )
        assert not np.array_equal(original.events[kind], changed.events[kind])


def test_predictions_at_t_unchanged_by_values_known_later(world):
    """Tested through the model, not only the arrays."""
    line, scaler = world["lines"][0], world["scaler"]
    later = _scramble_after(line, T_H)
    members = [_member(world["tensors"][0], s) for s in range(2)]
    preds = []
    for episode in (line, later):
        predictor = WM2Predictor(
            members, episode, build_tensors(episode, scaler), 48, 48, 6.0, 8.0,
            loss_start_prob=0.05,
        )  # fmt: skip
        snap = episode.snapshot(T_H)
        pending = snap.lots[(snap.lots["etch_node"] >= 0) & snap.lots["fail"].isna()]
        lot = predictor.lot_predictor()(None, snap, pending.head(20))
        lost = predictor.expected_lost(
            T_H, [("etch", 0, "none", 0.0), ("etch", 0, "reroute", 12.0)]
        )
        repair = [predictor.inspect_repair(T_H, kind, 0, 2.0) for kind in MODEL_TYPES]
        preds.append((lot, lost, repair))
    np.testing.assert_allclose(preds[0][0], preds[1][0], rtol=1e-6)
    np.testing.assert_allclose(preds[0][1], preds[1][1], rtol=1e-6)
    np.testing.assert_allclose(preds[0][2], preds[1][2], rtol=1e-6)


def test_permuting_etch_nodes_permutes_states(world):
    """Node order carries no identity."""
    import torch

    tensors = world["tensors"][0]
    member = _member(tensors)
    net = build_net(member["sizes"], member["n_products"], member["n_suppliers"], SMALL)
    net.load_state_dict(member["state_dict"])
    from wm2.wm2_events import window_inputs

    inputs = window_inputs(tensors, 200, 300, 330)
    perm = np.random.default_rng(1).permutation(inputs["etch"].shape[1])
    shuffled = dict(inputs, etch=inputs["etch"][:, perm])
    with torch.no_grad():
        a = net.run({k: torch.tensor(v[:, None]) for k, v in inputs.items()})
        b = net.run({k: torch.tensor(v[:, None]) for k, v in shuffled.items()})
    np.testing.assert_allclose(
        a["etch"][:, :, perm].numpy(), b["etch"].numpy(), atol=1e-6
    )
    np.testing.assert_allclose(a["dep"].numpy(), b["dep"].numpy(), atol=1e-6)


def _state() -> FlowState:
    """Two dep tools (10 wph each) feeding two chambers half and half (6 wph each)."""
    return FlowState(
        start_wph=8.0,
        dep_share=np.array([0.5, 0.5]),
        route=np.array([[0.5, 0.5], [0.5, 0.5]]),
        dep_cap=np.array([10.0, 10.0]),
        etch_cap=np.array([6.0, 6.0]),
        dep_queue=np.array([5.0, 5.0]),
        etch_queue=np.array([[3.0, 2.0], [1.0, 4.0]]),
    )


def test_simulate_conserves_wafers_under_every_action():
    state = _state()
    expected = state.wafers + state.start_wph * 24
    for kind in ("none", "hold", "reroute", "wet_clean", "inspect_repair"):
        plan, _ = action_plan("etch", 0, kind, 12.0, 6.0, 8.0, 2, 2)
        result = simulate(state, plan, 24, 48)
        assert math.isclose(result.etched.sum() + result.left, expected, rel_tol=1e-9)
        assert result.left < 1e-6


def test_simulate_reroute_moves_queue_hold_keeps_it():
    state = _state()
    hold, _ = action_plan("etch", 0, "hold", 4.0, 6.0, 8.0, 2, 2)
    reroute, _ = action_plan("etch", 0, "reroute", 4.0, 6.0, 8.0, 2, 2)
    held = simulate(state, hold, 24, 48).etched
    moved = simulate(state, reroute, 24, 48).etched
    assert held[:4, :, 0].sum() == 0 and moved[:4, :, 0].sum() == 0
    # During a hold the queue waits for chamber 0; a reroute sends it (and the
    # arrivals) to chamber 1, which is at capacity, so it shows over the whole run.
    assert moved[:, :, 1].sum() > held[:, :, 1].sum()
    assert held[4:, :, 0].sum() > moved[4:, :, 0].sum()


def test_action_plan_channels_and_downtime():
    plan, channels = action_plan("etch", 1, "inspect_repair", 2.0, 6.0, 8.0, 3, 4)
    assert plan.etch_down[:10, 1].all() and not plan.etch_down[:, 0].any()
    assert channels["etch"][:2, 1, 0].all() and channels["etch"][2:10, 1, 3].all()
    plan, channels = action_plan("dep", 2, "reroute", 12.0, 6.0, 8.0, 3, 4)
    assert plan.dep_reroute[:12, 2].all() and channels["dep"][:12, 2, 1].all()
    with pytest.raises(ValueError, match="unknown action"):
        action_plan("etch", 0, "teleport", 1.0, 6.0, 8.0, 3, 4)
    assert isinstance(FlowPlan.idle(2, 3, 4).dep_down, np.ndarray)


def test_train_member_runs_and_keeps_best_checkpoint(world):
    beats = []
    trained = train_member(
        world["tensors"][:1], world["tensors"][1:], SMALL, 0, world["depth"],
        progress=beats.append,
    )  # fmt: skip
    assert [b["step"] for b in beats] == [h["step"] for h in trained["history"]]
    assert all(b["member"] == 0 for b in beats)
    assert trained["best_step"] >= 0
    assert all(
        np.isfinite(h["train"]) and np.isfinite(h["val"]) for h in trained["history"]
    )


def _wm2(world) -> WM2Predictor:
    line, tensors = world["lines"][0], world["tensors"][0]
    members = [_member(tensors, s) for s in range(2)]
    return WM2Predictor(members, line, tensors, 48, 48, 6.0, 8.0, loss_start_prob=0.05)


def test_wm2_inspect_repair_mixes_repair_and_inspection_by_belief(world, monkeypatch):
    from wm2 import wm2_repair

    predictor = _wm2(world)
    repaired, inspected = predictor.expected_lost(
        T_H, [("etch", 0, "inspect_repair", 2.0), ("etch", 0, "hold", 2.0)]
    )
    lost, p = predictor.inspect_repair(T_H, "etch", 0, 2.0)
    assert 0.0 <= p <= 1.0
    assert math.isclose(lost, p * repaired + (1 - p) * inspected, rel_tol=1e-6)
    spec = SimpleNamespace(kind="inspect_repair", hours=2.0)
    entity = world["tensors"][0].released_ids["etch"][0]
    for forced in (0.0, 0.25, 1.0):
        monkeypatch.setattr(wm2_repair, "out_of_spec_prob", lambda *a, q=forced: q)
        predict = predictor.intervention_predictor()
        got = predict(None, T_H, entity, "etch", spec)["wafers_lost"]
        expected = forced * repaired + (1 - forced) * inspected
        assert math.isclose(got, expected, rel_tol=1e-6)


class _Tracker:
    """A WM0/WM1 tracker stand-in (both kinds take the same predictor path)."""

    hours = pd.DataFrame()
    trackers: dict = {}

    def refresh(self, data) -> None:
        self.hours = pd.DataFrame({"chamber_id": "C1", "hour": range(100), "wafers": 4})
        self.trackers = {"C1": object()}

    def expected_lost(self, chamber, actions, wafers) -> float:
        return float(np.sum(wafers) * 0.01)

    def prognosis(self, chamber, horizon_h=72.0) -> dict[str, float]:
        return {"p_within": 0.5}


def test_wm0_wm1_and_wm2_share_the_repair_mix(world, monkeypatch):
    """Inspect-and-repair goes through one mixing function."""
    from wm2 import wm2_repair
    from wm2.wm2_gate import chamber_predictor

    beliefs = []

    def spy(p_repair, lost_repaired, lost_unrepaired):
        beliefs.append(p_repair)
        return 123.0

    monkeypatch.setattr(wm2_repair, "mix_repair", spy)
    spec = SimpleNamespace(kind="inspect_repair", hours=2.0)
    entity = world["tensors"][0].released_ids["etch"][0]
    wm2 = _wm2(world).intervention_predictor()
    chamber = chamber_predictor(_Tracker(), 48.0, 6.0, 8.0)
    assert wm2(None, T_H, entity, "etch", spec) == {"wafers_lost": 123.0}
    assert chamber(Released({}), T_H, "C1", "etch", spec) == {"wafers_lost": 123.0}
    assert len(beliefs) == 2 and beliefs[1] == 0.5
    hold = SimpleNamespace(kind="hold", hours=2.0)
    wm2(None, T_H, entity, "etch", hold)
    chamber(Released({}), T_H, "C1", "etch", hold)
    assert len(beliefs) == 2


SHORT = dataclasses.replace(SMALL, min_filter_h=12, min_rollout_h=12)


def test_cutoff_bounds_full_windows_unless_short_ones_are_allowed():
    assert cutoff_bounds(500, SMALL) == (96, 452)
    assert cutoff_bounds(500, SHORT) == (12, 488)


def test_make_sample_in_bounds_is_the_plain_window(world):
    from wm2.wm2_events import window_inputs

    tensors = world["tensors"][0]
    sample = make_sample(tensors, 300, SMALL)
    plain = window_inputs(tensors, 204, 300, 348)
    assert sample["valid"].all()
    for kind in MODEL_TYPES:
        np.testing.assert_array_equal(sample["inputs"][kind], plain[kind])


def test_make_sample_left_padding_equals_a_zero_state_start_at_hour_0(world):
    """In-run windows cut at hour 0 filter exactly as the predictor does."""
    import torch

    from wm2.wm2_events import window_inputs

    tensors, cutoff = world["tensors"][0], 30
    member = _member(tensors)
    net = build_net(member["sizes"], member["n_products"], member["n_suppliers"], SMALL)
    net.load_state_dict(member["state_dict"])
    sample = make_sample(tensors, cutoff, SHORT)
    pad = SHORT.window_h - cutoff
    assert not sample["valid"][:pad].any() and sample["valid"][pad:].all()
    plain = window_inputs(tensors, 0, cutoff, cutoff + SHORT.rollout_h)
    with torch.no_grad():
        padded = net.run(
            {k: torch.tensor(v[:, None]) for k, v in sample["inputs"].items()},
            valid=torch.tensor(sample["valid"][:, None]),
        )
        direct = net.run({k: torch.tensor(v[:, None]) for k, v in plain.items()})
    for kind in MODEL_TYPES:
        np.testing.assert_allclose(
            padded[kind][pad:].numpy(), direct[kind].numpy(), atol=1e-6
        )


def test_make_sample_rollout_cut_at_the_end_keeps_only_lots_before_it(world):
    tensors = world["tensors"][0]
    cutoff = tensors.n_hours - 20
    sample = make_sample(tensors, cutoff, SHORT)
    length = SHORT.window_h + SHORT.rollout_h
    assert all(v.shape[0] == length for v in sample["inputs"].values())
    assert sample["valid"].all()  # right padding needs no mask: no target uses it
    # Target lots were etched before the end (index = etch hour - window start).
    assert len(sample["etch_index"]) and (sample["etch_index"] < length - 28).all()


def test_train_member_warm_start_resumes_from_the_given_weights(world):
    import torch

    cfg = dataclasses.replace(SHORT, steps=2)
    first = train_member(
        world["tensors"][:1], [], cfg, 0, world["depth"], keep_optimizer=True
    )
    assert "optimizer" in first and first["best_step"] == -1
    resumed = train_member(
        world["tensors"][:1], [], dataclasses.replace(cfg, steps=0), 0,
        world["depth"], init=first,
    )  # fmt: skip
    for key, value in first["state_dict"].items():
        assert torch.equal(resumed["state_dict"][key], value)


def test_train_member_skips_batches_without_a_known_target(world):
    import torch

    blind = copy.deepcopy(world["tensors"][0])
    for target in ("fail", "depth_dev", "defect_count"):
        blind.lots[target] = np.nan
    cfg = dataclasses.replace(SHORT, steps=2)
    start = train_member([blind], [], dataclasses.replace(cfg, steps=0), 0,
                         world["depth"])  # fmt: skip
    trained = train_member([blind], [], cfg, 0, world["depth"], init=start)
    assert trained["skipped"] == 2
    for key, value in start["state_dict"].items():
        assert torch.equal(trained["state_dict"][key], value)


def test_build_tensors_skips_features_whose_scale_is_not_set(world):
    """In-run scalers leave a feature unset until it has data."""
    line, scaler = world["lines"][0], world["scaler"]
    unset = copy.deepcopy(scaler)
    names = line.features["etch"]
    j = names.index("depth_dev")
    unset.centre["etch"][j] = float("nan")
    unset.centre["lots"][LOT_TARGETS.index("fail")] = float("nan")
    full, partial = build_tensors(line, scaler), build_tensors(line, unset)
    out = list(full.event_names["etch"]).index("depth_dev")
    width = len(full.event_names["etch"])
    for kind in MODEL_TYPES:
        assert np.isfinite(partial.events[kind]).all()
    assert partial.events["etch"][:, :, width + out].sum() == 0  # no depth events
    assert full.events["etch"][:, :, width + out].sum() > 0
    fail_col = list(full.event_names["dep"]).index("lot_fail")
    dep_width = len(full.event_names["dep"])
    assert partial.events["dep"][:, :, dep_width + fail_col].sum() == 0
    keep = [i for i in range(width) if i != out]
    np.testing.assert_array_equal(
        partial.events["etch"][:, :, keep], full.events["etch"][:, :, keep]
    )


def test_depth_fail_thresholds_follow_the_fab_spec():
    config = {
        "spec": {"depth_dev_start_frac": 0.035, "depth_dev_full_frac": 0.070,
                 "wafer_pass_die_yield": 0.80},
        "products": {
            "prod_a": {"base_die_yield": 0.93, "spec_scale": 1.0},
            "prod_d": {"base_die_yield": 0.92, "spec_scale": 0.85},
        },
    }  # fmt: skip
    out = depth_fail_thresholds(config)
    assert math.isclose(out["prod_a"], 0.035 + (1 - 0.80 / 0.93) * 0.035)
    assert math.isclose(out["prod_d"], 0.85 * (0.035 + (1 - 0.80 / 0.92) * 0.035))


def test_depth_fail_prob_is_the_two_sided_normal_tail():
    import torch

    def phi(x):
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    mean, sd, thr = 0.01, 0.02, 0.04
    got = depth_fail_prob(torch.tensor(mean), torch.tensor(sd), torch.tensor(thr))
    expected = phi((-thr - mean) / sd) + 1 - phi((thr - mean) / sd)
    assert math.isclose(float(got), expected, rel_tol=1e-5)
