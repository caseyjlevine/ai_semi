"""WM2 line extraction: no look-ahead, fixed scaling, the by-episode pool split."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from wm2_fixtures import configs, episode

from wm2.wm2_data import (
    COUNT_FEATURES,
    LOT_TARGETS,
    extract_line,
    fit_refs,
    fit_scaler,
    load_wm2_config,
    pool_plan,
    product_family,
    select_seeds,
)

DAYS = 14
AS_OF_H = 250.0


def load_pools() -> dict:
    return {"pools": configs()["pools"]}


def load_wm_config() -> dict:
    return {"pool": configs()["wm_pool"]}


@pytest.fixture(scope="module")
def episodes():
    return [
        episode(7001, "single_bad_chamber", DAYS),
        episode(7002, "none", DAYS),
    ]


@pytest.fixture(scope="module")
def refs(episodes):
    return fit_refs(episodes[:1])


def test_pool_plan_default_config_split_140_20_40_with_balanced_test():
    plan = pool_plan(load_wm2_config(), load_pools()["pools"], load_wm_config()["pool"])
    wm_pool = load_wm_config()["pool"]
    n_wm_train = wm_pool["n_episodes"] - round(
        wm_pool["n_episodes"] * wm_pool["holdout_frac"]
    )
    start = load_pools()["pools"]["world_model_start"]
    assert (len(plan.train), len(plan.validation), len(plan.test)) == (140, 20, 40)
    parts = [set(plan.train), set(plan.validation), set(plan.test)]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert not set(plan.test) & set(range(start, start + n_wm_train))
    counts = pd.Series([plan.scenarios[s] for s in plan.test]).value_counts()
    assert counts.to_dict() == {
        k: 10 for k in ["none", *load_wm2_config()["pool"]["named_types"]]
    }
    # The 120 episodes built under the v1 plan keep their scenarios.
    types = load_wm2_config()["pool"]["named_types"]
    for i in range(120):
        expected = "none" if i % 2 == 0 else types[(i // 2) % 3]
        assert plan.scenarios[start + i] == expected


def test_pool_plan_test_overlapping_wm1_training_raises():
    cfg = load_wm2_config()
    cfg["pool"] = dict(cfg["pool"], n_episodes=16, n_validation=0, n_test=8)
    wm_pool = {"n_episodes": 16, "holdout_frac": 0.25}
    with pytest.raises(ValueError, match="overlap"):
        pool_plan(cfg, load_pools()["pools"], wm_pool)


def test_select_seeds_range_list_and_shards_cover_once():
    seeds = list(range(1160, 1200))
    assert select_seeds(seeds, "1160-1163") == [1160, 1161, 1162, 1163]
    assert select_seeds(seeds, "1161,1170") == [1161, 1170]
    shards = [select_seeds(seeds, None, f"{i}/3") for i in range(3)]
    assert sorted(sum(shards, [])) == seeds
    with pytest.raises(ValueError):
        select_seeds(seeds, "5,6")
    with pytest.raises(ValueError):
        select_seeds(seeds, None, "3/3")


def test_product_family_variant_maps_to_parent():
    assert product_family("prod_c_v2") == "prod_c"
    assert product_family("prod_a") == "prod_a"


def test_snapshot_full_data_equals_data_released_by_then(episodes, refs):
    """Style guide test (a): a snapshot sees exactly what was released by as_of_h."""
    full = episodes[0]
    n_hours = DAYS * 24
    late = extract_line(full, refs, n_hours).snapshot(AS_OF_H)
    early = extract_line(full.cut(as_of_h=AS_OF_H), refs, n_hours).snapshot(AS_OF_H)
    for kind in late.x:
        np.testing.assert_allclose(late.x[kind], early.x[kind], equal_nan=True)
        np.testing.assert_array_equal(late.actions[kind], early.actions[kind])
    np.testing.assert_allclose(late.line, early.line, equal_nan=True)
    for pair in late.adj:
        np.testing.assert_array_equal(late.adj[pair], early.adj[pair])
    columns = ["lot_id", "dep_node", "etch_node", *LOT_TARGETS]
    pd.testing.assert_frame_equal(late.lots[columns], early.lots[columns])


def test_snapshot_sort_labels_hidden_until_known(episodes, refs):
    line = extract_line(episodes[0], refs, DAYS * 24)
    snap = line.snapshot(AS_OF_H)
    fail = snap.x["etch"][:, :, line.features["etch"].index("fail")]
    # Sort comes at least 120 h after etch (configs/sim_default.toml sort_delay_h).
    assert np.isnan(fail[int(AS_OF_H) - 119 :]).all()
    assert np.isfinite(fail[: int(AS_OF_H) - 170]).any()
    processed = snap.x["etch"][:, :, line.features["etch"].index("processed")]
    assert np.isnan(processed[int(math.ceil(AS_OF_H)) :]).all()
    assert np.isnan(snap.line[int(AS_OF_H) :]).all()
    assert snap.lots["fail"].notna().sum() < line.snapshot().lots["fail"].notna().sum()


def test_scaler_held_out_episode_uses_training_centre(episodes, refs):
    train = extract_line(episodes[0], refs, DAYS * 24)
    held = extract_line(episodes[1], refs, DAYS * 24)
    scaler = fit_scaler([train])
    snap = held.snapshot()
    scaled = scaler.transform(snap, held.features)
    names = held.features["etch"]
    j = names.index("depth_dev")
    expected = (snap.x["etch"][:, :, j] - scaler.centre["etch"][j]) / scaler.spread[
        "etch"
    ][j]
    np.testing.assert_allclose(scaled["etch"][:, :, j], expected, rtol=1e-5)
    k = names.index("processed")
    assert names[k] in COUNT_FEATURES
    np.testing.assert_allclose(
        scaled["etch"][:, :, k],
        np.log1p(snap.x["etch"][:, :, k]) / scaler.spread["etch"][k],
        rtol=1e-5,
    )
    # The held-out episode's own spread is not what it was scaled by.
    own = np.nanstd(snap.x["etch"][:, :, j])
    assert not math.isclose(own, scaler.spread["etch"][j], rel_tol=1e-3)


def test_entities_by_type_with_sister_chambers(episodes, refs):
    line = extract_line(episodes[0], refs, DAYS * 24)
    counts = line.entities["type"].value_counts().to_dict()
    assert counts == {"dep": 3, "etch": 8, "met": 2}
    sisters = line.sisters()
    assert sisters.sum(axis=1).tolist() == [1] * 8


def test_snapshot_edges_after_grid_end_dropped_not_crash(episodes, refs):
    """Bug 2026-11-15 (pool seed 1005): a measurement after the last lot start made
    a metrology edge fall outside the hour grid, and snapshot() crashed."""
    line = extract_line(episodes[0], refs, n_hours=200)
    assert any((e["hour"] >= 200).any() for e in line.edges.values())
    snap = line.snapshot()
    assert all(a.shape[0] == 200 for a in snap.adj.values())
