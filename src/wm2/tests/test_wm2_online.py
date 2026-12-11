"""WM2 learning during the run: in-run references, scaling and refits."""

from __future__ import annotations

import builtins
import math

import numpy as np
import pytest
from wm2_fixtures import episode

from wm2.tables import Released
from wm2.wm2_data import LOT_TARGETS, extract_line
from wm2.wm2_model import WM2Config
from wm2.wm2_online import (
    OnlineConfig,
    OnlineWM2,
    grow_refs,
    grow_scaler,
    remap_rows,
    wm2_predictor,
)

DAYS = 21
TINY = WM2Config(window_h=96, rollout_h=48, lookback_h=48, batch=2, steps=1)
ONLINE = OnlineConfig(
    first_refit_h=48.0, refit_every_h=24.0, steps_per_refit=1, cold_steps=2,
    members=2, min_filter_h=12, min_rollout_h=12, min_ref_values=5,
)  # fmt: skip


@pytest.fixture(scope="module")
def run_data() -> Released:
    return episode(7311, "single_bad_chamber", DAYS)


@pytest.fixture(scope="module")
def chain(run_data) -> OnlineWM2:
    wm2 = OnlineWM2(TINY, ONLINE)
    for now_h in (24.0, 48.0, 72.0, 96.0):
        if wm2.due(now_h):
            wm2.refit(run_data, now_h)
    return wm2


def test_grow_refs_keeps_fixed_references(run_data):
    early = grow_refs(run_data.cut(as_of_h=48.0), None, 5)
    late = grow_refs(run_data.cut(as_of_h=400.0), early, 5)
    fresh = grow_refs(run_data.cut(as_of_h=400.0), None, 5)
    assert early is not None and early.products
    for family, depth in early.product_depth_um.items():
        assert late.product_depth_um[family] == depth
    assert late.products[: len(early.products)] == early.products
    assert any(  # the medians move with more data; the fixed ones do not
        not math.isclose(fresh.product_depth_um[f], d)
        for f, d in early.product_depth_um.items()
    )
    assert grow_refs(run_data.cut(as_of_h=0.5), None, 5) is None


def test_grow_scaler_fixes_entries_once_and_leaves_unknown_ones_unset(run_data):
    refs = grow_refs(run_data.cut(as_of_h=400.0), None, 5)
    early_line = extract_line(run_data.cut(as_of_h=48.0), refs, 48)
    early = grow_scaler(early_line, None, 5)
    fail = LOT_TARGETS.index("fail")
    assert math.isnan(early.centre["lots"][fail])  # no lot is sorted by 48 h
    late_line = extract_line(run_data.cut(as_of_h=400.0), refs, 400)
    late = grow_scaler(late_line, early, 5)
    assert np.isfinite(late.centre["lots"][fail])
    for kind in ("dep", "etch"):
        for old, new in zip(early.centre[kind], late.centre[kind], strict=True):
            assert math.isnan(old) or old == new


def test_remap_rows_new_names_start_from_other():
    import torch

    weight = torch.arange(6.0).reshape(3, 2)
    out = remap_rows(weight, ("a", "b", "other"), ("a", "b", "c", "other"))
    assert torch.equal(out[2], weight[2]) and torch.equal(out[3], weight[2])
    assert torch.equal(out[:2], weight[:2])
    with pytest.raises(ValueError, match="only grows"):
        remap_rows(weight, ("a", "b", "other"), ("a", "other"))


def test_refit_chain_skips_until_ready_then_warm_starts(chain):
    times = [e["now_h"] for e in chain.log]
    assert times == [48.0, 72.0, 96.0]  # nothing before first_refit_h
    assert all(e["status"] == "fitted" for e in chain.log)
    assert [e["steps"] for e in chain.log] == [2, 1, 1]  # cold, then warm
    assert chain.at(47.0) is None and chain.at(80.0).fitted_at_h == 72.0
    assert len(chain.latest.members) == ONLINE.members


def test_refit_uses_only_data_released_by_its_time(run_data):
    """Look-ahead through the chain: later data cannot change a fit."""
    import torch

    full, cut = OnlineWM2(TINY, ONLINE), OnlineWM2(TINY, ONLINE)
    for now_h in (48.0, 72.0):
        full.refit(run_data, now_h)
        cut.refit(run_data.cut(as_of_h=72.0), now_h)
    for a, b in zip(full.latest.members, cut.latest.members, strict=True):
        for key, value in a["state_dict"].items():
            assert torch.equal(value, b["state_dict"][key])
    settings = dict(horizon_h=48, max_drain_h=48, clean_h=6.0, repair_h=8.0,
                    loss_start_prob=0.05)  # fmt: skip
    t = 90.0
    one = wm2_predictor(full.latest, run_data, t, **settings)
    two = wm2_predictor(full.latest, run_data.cut(as_of_h=t), t, **settings)
    plans = [("etch", 0, "none", 0.0), ("etch", 0, "hold", 12.0)]
    np.testing.assert_allclose(one.expected_lost(t, plans), two.expected_lost(t, plans))


def test_refit_opens_no_pool_or_fitted_file(run_data, monkeypatch):
    """Tripwire: in-run fitting reads nothing from outside the run."""
    opened = []
    real_open = builtins.open

    def spy(file, *args, **kwargs):
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    wm2 = OnlineWM2(TINY, ONLINE)
    wm2.refit(run_data, 48.0)
    banned = ("wm2_pool", "wm_pool", "fitted", "history")
    assert not [p for p in opened if any(b in p for b in banned)]


def test_state_round_trip_continues_the_same_chain(chain, run_data):
    import torch

    carried = OnlineWM2.from_state(chain.state())
    assert [f.fitted_at_h for f in carried.fits] == [f.fitted_at_h for f in chain.fits]
    original = chain.copy()
    a, b = original.refit(run_data, 120.0), carried.refit(run_data, 120.0)
    assert a["status"] == b["status"] == "fitted"
    for m1, m2 in zip(original.latest.members, carried.latest.members, strict=True):
        for key, value in m1["state_dict"].items():
            assert torch.equal(value, m2["state_dict"][key])


def test_a_model_started_mid_run_refits_and_trains_only_after_its_start(run_data):
    start = 72.0
    wm2 = OnlineWM2(TINY, ONLINE, start_h=start)
    assert not wm2.due(100.0) and wm2.due(start + ONLINE.first_refit_h)
    assert wm2.train_cfg.min_filter_h == int(start) + ONLINE.min_filter_h
    entry = wm2.refit(run_data.cut(since_h=start), start + ONLINE.first_refit_h)
    assert entry["status"] == "fitted"
    assert OnlineWM2.from_state(wm2.state()).start_h == start
