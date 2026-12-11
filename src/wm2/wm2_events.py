"""WM2 model inputs: released values as events at the hour they become known.

A sequence built from a final snapshot feeds the model labels it would
not have when deployed. Here every released row enters the model at step
``k = ceil(known_at_h) - 1``, the hour during which it becomes known, as an event
carrying its value and its age (hours since the processing hour it describes). The
state after step ``k`` therefore depends only on rows with ``known_at_h <= k + 1``,
the same rule as ``LineEpisode.snapshot``.

Per entity type (deposition tools and etch chambers; WM2's lot head uses only these):

- ``events``: hours x nodes x (3 x features): scaled mean value, log1p(count) and mean
  age / :data:`AGE_SCALE_H` of the rows arriving that hour.
- ``drivers``: hours x nodes x (actions + 1): the maintenance-log action channels of
  that hour (known when taken) and log1p(wafers processed that hour) (known in real
  time). In a rollout a plan and the flow model supply them.

Deposition tools also receive their lots' outcomes (depth, defects, die yield, fail) as
events, so the additive lot head can tell a deposition fault from an etch fault.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from wm2.wm2_data import (
    ACTION_CHANNELS,
    COUNT_FEATURES,
    LineEpisode,
    Scaler,
    lot_target_names,
    product_family,
)

MODEL_TYPES = ("dep", "etch")
AGE_SCALE_H = 168.0
# Lot outcomes the dep and litho tools receive as events, and the lot head's targets.
DEP_OUTCOMES = ("depth_dev", "defect_count", "die_yield", "fail")
LITHO_OUTCOMES = ("defect_count", "die_yield", "fail")
HEAD_TARGETS = ("fail", "depth_dev", "defect_count")
OTHER = "other"


def active_model_types(obj: LineEpisode | EpisodeTensors) -> tuple[str, ...]:
    """Modelled node types of ``obj`` (adds ``litho`` when scanners are tracked)."""
    mapping = obj.features if isinstance(obj, LineEpisode) else obj.events
    return ("dep", "litho", "etch") if "litho" in mapping else MODEL_TYPES


def head_targets(has_litho: bool = False) -> tuple[str, ...]:
    """Lot head target names (adds ``cd_dev`` when scanners are tracked)."""
    return (*HEAD_TARGETS, "cd_dev") if has_litho else HEAD_TARGETS


@dataclass
class EpisodeTensors:
    """One episode as model inputs (see module docstring).

    Attributes:
        n_hours: Grid length, hours.
        events: Type -> hours x nodes x (3 x event features), float32.
        drivers: Type -> hours x nodes x (len(ACTION_CHANNELS) + 1), float32.
        event_names: Type -> event feature names.
        released_ids: Type -> released ID per node (never a model input).
        sisters: Etch nodes x etch nodes, True for chambers of one etch tool.
        lots: One row per lot with ``dep_node``, ``etch_node``, ``dep_hour``,
            ``etch_hour``, ``product_idx``, ``supplier_idx`` and per head target its
            raw value and ``<target>_known_h``.
        products: Product families (index order; last is ``other``).
        suppliers: Suppliers (index order; last is ``other``).
        processed_scale: Type -> divisor applied to log1p(wafers) in the drivers.
    """

    n_hours: int
    events: dict[str, np.ndarray]
    drivers: dict[str, np.ndarray]
    event_names: dict[str, tuple[str, ...]]
    released_ids: dict[str, list[str]]
    sisters: np.ndarray
    lots: pd.DataFrame
    products: tuple[str, ...]
    suppliers: tuple[str, ...]
    processed_scale: dict[str, float]


def event_names(line: LineEpisode) -> dict[str, tuple[str, ...]]:
    """Event features per type: every non-count feature, plus queues, plus (dep/litho)
    lot outcomes. Wafers processed is a driver, not an event."""
    names = {}
    for kind in active_model_types(line):
        base = tuple(f for f in line.features[kind] if f != "processed")
        extra = (
            DEP_OUTCOMES
            if kind == "dep"
            else (LITHO_OUTCOMES if kind == "litho" else ())
        )
        names[kind] = base + tuple(f"lot_{o}" for o in extra)
    return names


def _bucket(known_h: np.ndarray, n_hours: int) -> np.ndarray:
    """Step at which a value known at ``known_h`` enters: ceil(known_h) - 1.

    Values never known (NaN or inf) get step ``n_hours``, outside the grid.
    """
    known_h = np.asarray(known_h, float)
    steps = np.full(known_h.shape, n_hours, dtype=np.int64)
    finite = np.isfinite(known_h)
    steps[finite] = np.ceil(known_h[finite]).astype(np.int64) - 1
    return steps


def build_tensors(line: LineEpisode, scaler: Scaler) -> EpisodeTensors:
    """Model inputs of one episode, with fixed training-pool scaling.

    Args:
        line: The episode (from ``extract_line``); its future rows are only ever
            placed at the hour they become known.
        scaler: Fixed :class:`~wm2.wm2_data.Scaler` (training pool, or
            in-run). A feature whose centre or spread is NaN contributes no events.

    Returns:
        The episode's :class:`EpisodeTensors`.
    """
    n_t = line.n_hours
    names = event_names(line)
    full = line.snapshot()
    events, drivers, ids, proc_scale = {}, {}, {}, {}
    kinds = active_model_types(line)
    lot_names = lot_target_names(line.refs)
    for kind in kinds:
        feats = line.features[kind]
        n_nodes = line.n_nodes(kind)
        rows = line.rows[kind]
        centre = np.asarray(scaler.centre[kind], float)
        spread = np.asarray(scaler.spread[kind], float)
        out_names = names[kind]
        n_f = len(out_names)
        sums = np.zeros((n_t, n_nodes, n_f))
        counts = np.zeros((n_t, n_nodes, n_f))
        ages = np.zeros((n_t, n_nodes, n_f))
        processed = np.zeros((n_t, n_nodes))
        proc_j = feats.index("processed")
        proc_scale[kind] = float(scaler.spread[kind][proc_j])
        is_proc = rows.feat == proc_j
        np.add.at(processed, (rows.hour[is_proc], rows.node[is_proc]), 1.0)
        keep = ~is_proc
        step = _bucket(rows.known_h[keep], n_t)
        # In-run scalers leave a feature unset (NaN) until it has data; skip it.
        scaled_ok = np.isin(feats, COUNT_FEATURES) | (
            np.isfinite(centre) & np.isfinite(spread)
        )
        ok = (step >= 0) & (step < n_t) & scaled_ok[rows.feat[keep]]
        src = rows.feat[keep][ok]
        remap = np.array(
            [out_names.index(f) if f != "processed" else -1 for f in feats]
        )
        col = remap[src]
        value = rows.value[keep][ok]
        is_count = np.isin(np.array(feats)[src], COUNT_FEATURES)
        scaled = np.where(is_count, 0.0, (value - centre[src]) / spread[src])
        age = step[ok] + 1 - rows.hour[keep][ok]
        index = (step[ok], rows.node[keep][ok], col)
        np.add.at(sums, index, scaled)
        np.add.at(counts, index, 1.0)
        np.add.at(ages, index, age)
        if kind == "dep":
            _upstream_lot_events(
                full.lots, scaler, lot_names, out_names, n_t, sums, counts, ages,
                "dep_node", "dep_out_h", DEP_OUTCOMES,
            )  # fmt: skip
        elif kind == "litho":
            _upstream_lot_events(
                full.lots, scaler, lot_names, out_names, n_t, sums, counts, ages,
                "litho_node", "litho_out_h", LITHO_OUTCOMES,
            )  # fmt: skip
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
            mean_age = np.where(counts > 0, ages / np.maximum(counts, 1), 0.0)
        events[kind] = np.concatenate(
            [mean, np.log1p(counts), mean_age / AGE_SCALE_H], axis=2
        ).astype(np.float32)
        acts = full.actions[kind]
        drivers[kind] = np.concatenate(
            [acts, np.log1p(processed)[:, :, None] / proc_scale[kind]], axis=2
        ).astype(np.float32)
        table = line.entities[line.entities["type"] == kind].sort_values("node")
        ids[kind] = table["released_id"].tolist()
    products = (*line.refs.products, OTHER)
    suppliers = (*line.refs.suppliers, OTHER)
    return EpisodeTensors(
        n_hours=n_t,
        events=events,
        drivers=drivers,
        event_names=names,
        released_ids=ids,
        sisters=line.sisters(),
        lots=_lot_targets(full.lots, products, suppliers, "litho" in kinds),
        products=products,
        suppliers=suppliers,
        processed_scale=proc_scale,
    )


def _upstream_lot_events(
    lots, scaler, lot_names, names, n_t, sums, counts, ages, node_col, out_col, outcomes
) -> None:
    """Each lot's outcomes, as events of its upstream tool when they become known."""
    centre = dict(zip(lot_names, scaler.centre["lots"], strict=True))
    spread = dict(zip(lot_names, scaler.spread["lots"], strict=True))
    ok = lots[node_col] >= 0
    for outcome in outcomes:
        if not (np.isfinite(centre[outcome]) and np.isfinite(spread[outcome])):
            continue  # an in-run scaler entry not set yet
        known = lots.loc[ok, f"{outcome}_known_h"].to_numpy(float)
        value = lots.loc[ok, outcome].to_numpy(float)
        node = lots.loc[ok, node_col].to_numpy(int)
        hour = np.floor(lots.loc[ok, out_col].to_numpy(float))
        step = _bucket(np.where(np.isfinite(known), known, np.inf), n_t)
        valid = np.isfinite(known) & np.isfinite(value) & (step >= 0) & (step < n_t)
        col = names.index(f"lot_{outcome}")
        index = (step[valid], node[valid], np.full(valid.sum(), col))
        np.add.at(sums, index, (value[valid] - centre[outcome]) / spread[outcome])
        np.add.at(counts, index, 1.0)
        np.add.at(ages, index, step[valid] + 1 - hour[valid])


def _lot_targets(
    lots: pd.DataFrame, products, suppliers, has_litho: bool = False
) -> pd.DataFrame:
    """Lots with a known path, their processing hours and the head's raw targets."""
    mask = (lots["dep_node"] >= 0) & (lots["etch_node"] >= 0)
    if has_litho:
        mask &= lots["litho_node"] >= 0
    lots = lots[mask].copy()
    family = lots["product"].map(product_family)
    cols: dict[str, Any] = {
        "lot_id": lots["lot_id"].to_numpy(),
        "dep_node": lots["dep_node"].to_numpy(int),
        "etch_node": lots["etch_node"].to_numpy(int),
        "dep_hour": np.floor(lots["dep_out_h"].to_numpy(float)).astype(int),
        "etch_hour": np.floor(lots["etch_out_h"].to_numpy(float)).astype(int),
        "product_idx": family.map({p: i for i, p in enumerate(products)})
        .fillna(len(products) - 1)
        .astype(int)
        .to_numpy(),
        "supplier_idx": lots["supplier"]
        .map({s: i for i, s in enumerate(suppliers)})
        .fillna(len(suppliers) - 1)
        .astype(int)
        .to_numpy(),
    }
    if has_litho:
        cols["litho_node"] = lots["litho_node"].to_numpy(int)
        cols["litho_hour"] = np.floor(lots["litho_out_h"].to_numpy(float)).astype(int)
    out = pd.DataFrame(cols)
    for target in head_targets(has_litho):
        out[target] = lots[target].to_numpy(float)
        out[f"{target}_known_h"] = lots[f"{target}_known_h"].to_numpy(float)
    return out.reset_index(drop=True)


def window_inputs(
    tensors: EpisodeTensors, start: int, cutoff: int, end: int
) -> dict[str, np.ndarray]:
    """Inputs for steps ``start .. end - 1``: events only before ``cutoff``.

    From ``cutoff`` on (the rollout) nothing is observed, so events are zero; the
    drivers stay (logged ones in training, a plan's at prediction time).

    Returns:
        Type -> hours x nodes x (events + drivers), float32.
    """
    if not 0 <= start <= cutoff <= end <= tensors.n_hours:
        raise ValueError(
            f"need 0 <= start <= cutoff <= end <= {tensors.n_hours}, "
            f"got {start}, {cutoff}, {end}"
        )
    out = {}
    for kind in active_model_types(tensors):
        ev = tensors.events[kind][start:end].copy()
        ev[cutoff - start :] = 0.0
        out[kind] = np.concatenate([ev, tensors.drivers[kind][start:end]], axis=2)
    return out


def input_sizes(tensors: EpisodeTensors) -> dict[str, int]:
    """Per-type input width (events + drivers)."""
    return {
        k: tensors.events[k].shape[2] + tensors.drivers[k].shape[2]
        for k in active_model_types(tensors)
    }


def n_drivers() -> int:
    """Driver width: action channels plus wafers processed."""
    return len(ACTION_CHANNELS) + 1
