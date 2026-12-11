"""WM2's ship decision: paired bootstrap over test episodes against every baseline.

The gate rule: WM2 ships only if it beats WM0,
WM1 and both model-free baselines on the 40 test episodes. Here "beats" means the
paired bootstrap 95% CI of ``metric(WM2) - metric(baseline)`` lies wholly below zero,
for mean decision regret (interventions) and for lot fail-fraction MAE (lot yield).
Episodes are resampled, not decision points, since points of one episode share its
fault and state.

Inputs are the per-row tables the gate writes (``intervention_eval.csv``,
``lot_yield_eval.csv``); nothing here touches the simulator or the fault side.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

POINT_KEYS = ["seed", "t_h", "entity_released", "role"]


def read_eval_csv(path) -> pd.DataFrame:
    """Read a gate table; only empty cells are missing.

    pandas' default NA strings include "null" and "None", so the baseline named
    "null" became NaN and dropped out of the Nov 15 gate.

    Args:
        path: CSV written by ``DataFrame.to_csv`` (NaN written as an empty cell).

    Returns:
        The table, with model and action names kept as written.
    """
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def mean_regret(rows: pd.DataFrame) -> float:
    """Mean decision regret per decision point, dollars."""
    return float(rows.drop_duplicates(POINT_KEYS)["regret_usd"].mean())


def lot_mae(rows: pd.DataFrame) -> float:
    """Mean absolute error of lot fail fraction."""
    return float(rows["error"].abs().mean())


def paired_bootstrap(
    rows: pd.DataFrame,
    model: str,
    reference: str,
    metric: Callable[[pd.DataFrame], float],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """``metric(model) - metric(reference)`` over the shared seeds, with a 95% CI.

    Raises:
        ValueError: If the two models share no seed.
    """
    a = rows[rows["model"] == model]
    b = rows[rows["model"] == reference]
    seeds = np.intersect1d(a["seed"].unique(), b["seed"].unique())
    if not len(seeds):
        raise ValueError(f"{model} and {reference} share no seeds")
    a_by, b_by = dict(tuple(a.groupby("seed"))), dict(tuple(b.groupby("seed")))

    def diff(pick) -> float:
        return metric(pd.concat([a_by[s] for s in pick])) - metric(
            pd.concat([b_by[s] for s in pick])
        )

    rng = np.random.default_rng(seed)
    draws = [diff(rng.choice(seeds, len(seeds), replace=True)) for _ in range(n_boot)]
    return {
        "model": model,
        "reference": reference,
        "difference": diff(seeds),
        "lo": float(np.quantile(draws, 0.025)),
        "hi": float(np.quantile(draws, 0.975)),
        "episodes": int(len(seeds)),
    }


def ship_decision(
    intervention: pd.DataFrame,
    lots: pd.DataFrame,
    wm2: str,
    intervention_baselines: list[str],
    lot_baselines: list[str],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Paired comparisons of WM2 with every baseline, and the ship decision.

    Returns:
        ``comparisons`` (one per baseline and metric, with ``beats``), ``ships``
        (True only if WM2 beats every baseline on both tests) and ``missing``
        (baselines absent from the tables, which block shipping).
    """
    comparisons, missing = [], []
    tests = (
        ("regret_usd", intervention, intervention_baselines, mean_regret),
        ("lot_mae", lots, lot_baselines, lot_mae),
    )
    for name, table, baselines, metric in tests:
        for baseline in baselines:
            if baseline not in set(table["model"]):
                missing.append(baseline)
                continue
            result = paired_bootstrap(table, wm2, baseline, metric, n_boot, seed)
            result |= {"metric": name, "beats": bool(result["hi"] < 0)}
            comparisons.append(result)
    ships = not missing and bool(comparisons) and all(c["beats"] for c in comparisons)
    return {"comparisons": comparisons, "ships": ships, "missing": missing}
