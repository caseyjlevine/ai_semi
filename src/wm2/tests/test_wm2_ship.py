"""WM2 ship decision: paired bootstrap against every baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wm2.wm2_ship import (
    lot_mae,
    mean_regret,
    paired_bootstrap,
    read_eval_csv,
    ship_decision,
)


def _intervention(model: str, regret_by_seed: dict[int, float]) -> pd.DataFrame:
    rows = []
    for seed, regret in regret_by_seed.items():
        for action in ("none", "wet_clean"):
            rows.append({"model": model, "seed": seed, "t_h": 200.0,
                         "entity_released": "A", "role": "culprit", "action": action,
                         "regret_usd": regret})  # fmt: skip
    return pd.DataFrame(rows)


def _lots(model: str, error: float, seeds=range(10)) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {"model": model, "seed": np.repeat(list(seeds), 5),
         "error": error + rng.normal(0, 0.001, 5 * len(seeds))}
    )  # fmt: skip


def test_mean_regret_counts_each_point_once():
    rows = _intervention("m", {1: 100.0, 2: 300.0})
    assert mean_regret(rows) == pytest.approx(200.0)
    assert lot_mae(pd.DataFrame({"error": [-0.1, 0.3]})) == pytest.approx(0.2)


def test_paired_bootstrap_clear_win_has_ci_below_zero():
    seeds = range(10)
    rows = pd.concat(
        [
            _intervention("wm2", {s: 100.0 + s for s in seeds}),
            _intervention("base", {s: 500.0 + s for s in seeds}),
        ]
    )
    result = paired_bootstrap(rows, "wm2", "base", mean_regret, n_boot=200)
    assert result["difference"] == pytest.approx(-400.0)
    assert result["hi"] < 0 and result["episodes"] == 10
    with pytest.raises(ValueError, match="share no seeds"):
        paired_bootstrap(rows, "wm2", "nobody", mean_regret, n_boot=10)


def test_ship_decision_needs_every_baseline_beaten():
    seeds = range(10)
    intervention = pd.concat(
        [
            _intervention("wm2", {s: 100.0 for s in seeds}),
            _intervention("flow", {s: 400.0 for s in seeds}),
            _intervention("wm0", {s: 50.0 for s in seeds}),
        ]
    )
    lots = pd.concat([_lots("wm2", 0.01), _lots("prior", 0.05)])
    decision = ship_decision(intervention, lots, "wm2", ["flow", "wm0"], ["prior"], 200)
    beats = {c["reference"]: c["beats"] for c in decision["comparisons"]}
    assert beats == {"flow": True, "wm0": False, "prior": True}
    assert decision["ships"] is False
    wins = ship_decision(intervention, lots, "wm2", ["flow"], ["prior"], 200)
    assert wins["ships"] is True
    blocked = ship_decision(intervention, lots, "wm2", ["flow", "wm1"], ["prior"], 200)
    assert blocked["missing"] == ["wm1"] and blocked["ships"] is False


def test_read_eval_csv_model_named_null_survives_round_trip(tmp_path):
    """Nov 15 gate: pandas read the baseline "null" as NaN, so it went missing."""
    rows = pd.DataFrame(
        {"model": ["null", "flow"], "action": ["none", "hold"], "se": [np.nan, 1.5]}
    )
    path = tmp_path / "eval.csv"
    rows.to_csv(path, index=False)
    back = read_eval_csv(path)
    assert back["model"].tolist() == ["null", "flow"]
    assert back["action"].tolist() == ["none", "hold"]
    assert np.isnan(back["se"].iloc[0]) and back["se"].iloc[1] == pytest.approx(1.5)
