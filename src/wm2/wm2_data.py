"""WM2 data: the whole line as an hourly graph, built from released data only.

Entities are deposition tools, etch chambers and metrology tools. They are known only by
type and position in the graph: released IDs change between episodes and are never
features. Every released value becomes a row ``(hour, node, feature, value, known_h)``:

- ``hour``: the fab hour the value describes (when the wafer was processed, or when a
  lot waited in a queue);
- ``known_h``: when the value was released (its ``known_at_h``).

:meth:`LineEpisode.snapshot` aggregates only rows with ``known_h <= as_of_h``. A delayed
label (metrology, defect map, sort yield) therefore shows up at its processing hour only
once it is known, so there is no look-ahead by construction.

Fixed scaling: :func:`fit_refs` and :func:`fit_scaler` take
reference values and spreads from the training pool once; every episode, training or
held out, is scaled with them.
"""

from __future__ import annotations

import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wm2.defects import MAP_SIZE, RADIAL_BINS, decode_wafer_map, polar_features
from wm2.tables import Released

WM2_CONFIG = Path(__file__).resolve().parent / "configs" / "wm2.toml"
DONE_MARKER = "DONE.json"
ENTITY_TYPES = ("dep", "etch", "met")
ACTION_CHANNELS = ("hold", "reroute", "clean", "repair")
# Maintenance-log kind -> action channel; open intervals are closed by the *_end kinds.
MAINT_CHANNEL = {
    "hold": "hold",
    "engineer_hold": "hold",
    "reroute": "reroute",
    "wet_clean": "clean",
    "pm": "clean",
    "repair": "repair",
}
END_KINDS = {"hold_end": "hold", "reroute_end": "reroute"}
RING_FEATURES = tuple(f"defect_ring_{r}" for r in range(RADIAL_BINS))
DEFECT_FEATURES = ("defect_count", *RING_FEATURES)
OUTCOME_FEATURES = ("depth_dev", *DEFECT_FEATURES, "die_yield", "fail")
# Count features hold how many rows fell in a cell (wafers processed, lots queued);
# all other features are cell means.
COUNT_FEATURES = ("processed", "queue_lots")
LOT_TARGETS = ("film_dev_um", *OUTCOME_FEATURES)
LINE_COUNTS = ("lots_started", "lots_at_dep", "lots_at_etch", "wafers_awaiting_sort")
SHARE_WINDOW_H = 24.0
_VARIANT = re.compile(r"_v\d+$")


def load_wm2_config(path: Path = WM2_CONFIG) -> dict[str, Any]:
    """Read ``configs/wm2.toml``."""
    with Path(path).open("rb") as handle:
        return tomllib.load(handle)


def product_family(product: str) -> str:
    """Product name without a released variant suffix (``prod_c_v2`` -> ``prod_c``).

    A new product variant is released under its own label; the fab knows its parent,
    so it shares the parent's reference depth.
    """
    return _VARIANT.sub("", str(product))


# --------------------------------------------------------------------- pool plan
@dataclass(frozen=True)
class PoolPlan:
    """Seeds, scenarios and the by-episode split of the WM2 pool.

    Attributes:
        scenarios: Seed -> ``"none"`` or a named fault type.
        train: Training seeds (also the tier-2 seeds).
        validation: Model-selection seeds.
        test: Gate seeds, scored once (disjoint from WM0/WM1 training seeds).
    """

    scenarios: dict[int, str]
    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]


def pool_plan(
    wm2_cfg: dict[str, Any], pools: dict[str, Any], wm_pool_cfg: dict[str, Any]
) -> PoolPlan:
    """The WM2 pool from ``configs/wm2.toml``, ``seeds.toml`` and WM0/WM1's pool.

    Args:
        wm2_cfg: Loaded ``wm2.toml``.
        pools: ``seeds.toml`` ``[pools]`` table.
        wm_pool_cfg: ``world_model.toml`` ``[pool]`` table (WM0/WM1's split).

    Returns:
        The plan. Train and validation: even index fault-free, odd index cycles the
        named types. Test: cycles fault-free and the named types, equally many each.

    Raises:
        ValueError: If the pool is larger than the world-model seed range, the split
            sizes are invalid, the test size is not a multiple of the scenario count,
            or test seeds overlap WM0/WM1 training seeds.
    """
    cfg = wm2_cfg["pool"]
    start, count = pools["world_model_start"], pools["world_model_count"]
    n, n_val, n_test = (int(cfg[k]) for k in ("n_episodes", "n_validation", "n_test"))
    if not 0 < n <= count:
        raise ValueError(f"n_episodes must be in 1..{count}, got {n}")
    if n_val < 0 or n_test < 8 or n_val + n_test >= n:
        raise ValueError(
            f"need n_validation >= 0, n_test >= 8 and both below {n}; "
            f"got {n_val} and {n_test}"
        )
    types = list(cfg["named_types"])
    kinds = ["none", *types]
    if n_test % len(kinds):
        raise ValueError(
            f"n_test {n_test} must be a multiple of {len(kinds)} scenarios"
        )
    n_fit = n - n_test
    scenarios = {
        start + i: "none" if i % 2 == 0 else types[(i // 2) % len(types)]
        for i in range(n_fit)
    }
    scenarios |= {start + n_fit + j: kinds[j % len(kinds)] for j in range(n_test)}
    seeds = sorted(scenarios)
    train = tuple(seeds[: n_fit - n_val])
    validation = tuple(seeds[n_fit - n_val : n_fit])
    test = tuple(seeds[n_fit:])
    wm_n = int(wm_pool_cfg["n_episodes"])
    wm_hold = max(1, int(round(wm_n * wm_pool_cfg["holdout_frac"])))
    wm_train = set(range(start, start + wm_n - wm_hold))
    overlap = wm_train & set(test)
    if overlap:
        raise ValueError(f"test seeds overlap WM0/WM1 training: {sorted(overlap)}")
    return PoolPlan(scenarios, train, validation, test)


def select_seeds(
    seeds: tuple[int, ...] | list[int],
    spec: str | None = None,
    shard: str | None = None,
) -> list[int]:
    """A subset of ``seeds`` for one job, so long jobs can be split across machines.

    Args:
        seeds: The full list, in order.
        spec: ``"1160-1179"`` (inclusive range) or ``"1160,1163"``; None keeps all.
        shard: ``"i/n"``: every n-th seed starting at the i-th (0-based), applied after
            ``spec``. Shards ``0/n .. n-1/n`` cover the list exactly once.

    Raises:
        ValueError: On a malformed spec or shard, or seeds outside ``seeds``.
    """
    chosen = list(seeds)
    if spec:
        if "-" in spec:
            lo, hi = (int(x) for x in spec.split("-", 1))
            wanted = set(range(lo, hi + 1))
        else:
            wanted = {int(x) for x in spec.split(",")}
        unknown = sorted(wanted - set(chosen))
        if "," in spec and unknown:
            raise ValueError(f"seeds {unknown} are not in this list")
        chosen = [s for s in chosen if s in wanted]
    if shard:
        index, count = (int(x) for x in shard.split("/", 1))
        if not 0 <= index < count:
            raise ValueError(f"shard must be i/n with 0 <= i < n, got {shard!r}")
        chosen = chosen[index::count]
    return chosen


def load_pool(
    seeds: tuple[int, ...] | list[int], pool_dir: Path
) -> dict[int, Released]:
    """Released data of finished pool episodes.

    Raises:
        FileNotFoundError: If an episode is missing or unfinished (no marker); build
            the pool with ``scripts/fit_wm2.py pool``.
    """
    out = {}
    for seed in seeds:
        folder = Path(pool_dir) / str(seed)
        if not (folder / DONE_MARKER).exists():
            raise FileNotFoundError(
                f"WM2 pool episode {seed} missing or unfinished in {pool_dir}; "
                "run scripts/fit_wm2.py pool"
            )
        out[int(seed)] = Released.from_parquet(folder)
    return out


# ------------------------------------------------------------------- references
@dataclass
class Refs:
    """Reference values fixed from the training pool (never per episode).

    Attributes:
        product_depth_um: Product family -> median measured etch depth, µm.
        supplier_film_um: Supplier -> median measured film thickness, µm.
        sensors: Sensor lot-mean columns used as etch features.
        products: Product families seen in training (others map to ``other``).
        suppliers: Suppliers seen in training.
        wafers_per_lot: Wafers per lot.
    """

    product_depth_um: dict[str, float]
    supplier_film_um: dict[str, float]
    sensors: tuple[str, ...]
    products: tuple[str, ...]
    suppliers: tuple[str, ...]
    wafers_per_lot: int
    product_cd_um: dict[str, float] = field(default_factory=dict)
    litho_sensors: tuple[str, ...] = ()

    @property
    def has_litho(self) -> bool:
        """True when litho / ADI CD references exist."""
        return bool(self.product_cd_um)

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready copy."""
        out: dict[str, Any] = {
            "product_depth_um": self.product_depth_um,
            "supplier_film_um": self.supplier_film_um,
            "sensors": list(self.sensors),
            "products": list(self.products),
            "suppliers": list(self.suppliers),
            "wafers_per_lot": self.wafers_per_lot,
        }
        if self.product_cd_um:
            out["product_cd_um"] = self.product_cd_um
        if self.litho_sensors:
            out["litho_sensors"] = list(self.litho_sensors)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Refs:
        """Inverse of :meth:`as_dict`."""
        return cls(
            dict(data["product_depth_um"]),
            dict(data["supplier_film_um"]),
            tuple(data["sensors"]),
            tuple(data["products"]),
            tuple(data["suppliers"]),
            int(data["wafers_per_lot"]),
            dict(data.get("product_cd_um", {})),
            tuple(data.get("litho_sensors", ())),
        )


def lot_target_names(refs: Refs) -> tuple[str, ...]:
    """Lot outcome columns for ``refs`` (adds ``cd_dev`` when litho is tracked)."""
    return (
        ("film_dev_um", "cd_dev", *OUTCOME_FEATURES) if refs.has_litho else LOT_TARGETS
    )


def fit_refs(episodes: list[Released]) -> Refs:
    """Reference depths, films, sensors and categories from training episodes.

    Raises:
        ValueError: If no episode has etch-depth and film metrology.
    """
    depth, film, cd, sensors, litho_sensors, lot_size = [], [], [], None, (), 0
    for data in episodes:
        sensor, met = data.table("sensor"), data.table("metrology")
        litho = data.table("litho")
        starts = _starts(data.table("lot_history"))
        if sensor.empty or met.empty:
            continue
        cols = tuple(c for c in sensor.columns if c.endswith("_mean"))
        sensors = sensors or cols
        lot_size = max(lot_size, int(sensor["slot"].max()))
        etch = met[met["kind"] == "etch_depth"].merge(
            sensor[["wafer_uid", "product"]], on="wafer_uid"
        )
        depth.append(etch.assign(family=etch["product"].map(product_family)))
        dep = met[met["kind"] == "film"].merge(
            starts[["lot_id", "supplier"]], on="lot_id"
        )
        film.append(dep)
        if not litho.empty:
            litho_sensors = litho_sensors or tuple(
                c for c in litho.columns if c.endswith("_mean")
            )
            adi = met[met["kind"] == "adi_cd"]
            if len(adi):
                if "product" in litho.columns:
                    adi = adi.merge(litho[["wafer_uid", "product"]], on="wafer_uid")
                else:
                    adi = adi.merge(starts[["lot_id", "product"]], on="lot_id")
                cd.append(adi.assign(family=adi["product"].map(product_family)))
    if not depth or not film:
        raise ValueError("no etch-depth or film metrology in the training episodes")
    depth_all, film_all = pd.concat(depth), pd.concat(film)
    cd_map: dict[str, float] = {}
    if cd:
        cd_all = pd.concat(cd)
        cd_map = {
            str(k): float(v)
            for k, v in cd_all.groupby("family")["mean_um"].median().items()
        }
    return Refs(
        product_depth_um={
            str(k): float(v)
            for k, v in depth_all.groupby("family")["mean_um"].median().items()
        },
        supplier_film_um={
            str(k): float(v)
            for k, v in film_all.groupby("supplier")["mean_um"].median().items()
        },
        sensors=tuple(sensors),
        products=tuple(sorted(depth_all["family"].unique())),
        suppliers=tuple(sorted(film_all["supplier"].unique())),
        wafers_per_lot=lot_size,
        product_cd_um=cd_map,
        litho_sensors=tuple(litho_sensors),
    )


# --------------------------------------------------------------------- episode
@dataclass
class Rows:
    """Released values of one entity type as parallel arrays (see module docstring)."""

    hour: np.ndarray
    node: np.ndarray
    feat: np.ndarray
    value: np.ndarray
    known_h: np.ndarray


@dataclass
class LineSnapshot:
    """What was known about the line at ``as_of_h`` (unscaled).

    Attributes:
        as_of_h: Snapshot time, hours.
        x: Type -> hours x nodes x features. Mean features are NaN where nothing is
            known; count features are NaN for hours not yet complete.
        actions: Type -> hours x nodes x :data:`ACTION_CHANNELS` (0/1; 0 after
            ``as_of_h``, where a plan supplies them).
        line: Hours x line features (WIP counts and mix shares; NaN after ``as_of_h``).
        adj: ``(src, dst)`` type pair -> hours x src nodes x dst nodes, wafers moved.
        lots: One row per lot; path and targets NaN (node -1) until known.
    """

    as_of_h: float
    x: dict[str, np.ndarray]
    actions: dict[str, np.ndarray]
    line: np.ndarray
    adj: dict[tuple[str, str], np.ndarray]
    lots: pd.DataFrame


@dataclass
class LineEpisode:
    """One episode's released data as an hourly graph (built by :func:`extract_line`).

    Attributes:
        n_hours: Hours in the grid.
        entities: Columns ``released_id``, ``type``, ``node`` (index within type),
            ``group`` (etch tool of a chamber, else the entity itself).
        features: Type -> feature names.
        rows: Type -> released values.
        actions: Maintenance intervals: ``type``, ``node``, ``channel``, ``start_h``,
            ``end_h``, ``known_h`` (start known), ``end_known_h``.
        edges: ``(src, dst)`` -> arrays ``hour``, ``src``, ``dst``, ``wafers``,
            ``known_h``.
        lots: One row per lot: ``lot_id``, ``product``, ``supplier``, ``start_h``,
            ``dep_node``, ``dep_out_h``, ``etch_node``, ``etch_in_h``, ``etch_out_h``,
            ``sort_h``, each :data:`LOT_TARGETS` with ``<target>_known_h``.
        line_names: Names of the line features.
        refs: The references used.
    """

    n_hours: int
    entities: pd.DataFrame
    features: dict[str, tuple[str, ...]]
    rows: dict[str, Rows]
    actions: pd.DataFrame
    edges: dict[tuple[str, str], dict[str, np.ndarray]]
    lots: pd.DataFrame
    line_names: tuple[str, ...]
    refs: Refs
    _cache: dict = field(default_factory=dict, repr=False)

    def n_nodes(self, kind: str) -> int:
        """Entities of one type."""
        return int((self.entities["type"] == kind).sum())

    def sisters(self) -> np.ndarray:
        """Etch nodes x etch nodes: True for two chambers of the same etch tool."""
        etch = self.entities[self.entities["type"] == "etch"].sort_values("node")
        groups = etch["group"].to_numpy()
        return (groups[:, None] == groups[None, :]) & ~np.eye(len(groups), dtype=bool)

    def snapshot(self, as_of_h: float = math.inf) -> LineSnapshot:
        """Aggregate everything known by ``as_of_h`` (no look-ahead).

        Args:
            as_of_h: Snapshot time, hours (``inf`` for the full episode, training only).

        Raises:
            ValueError: If ``as_of_h`` is NaN.
        """
        if as_of_h is None or np.isnan(as_of_h):
            raise ValueError(f"as_of_h must be a number of hours, got {as_of_h!r}")
        n_t = self.n_hours
        complete = np.arange(n_t) + 1.0 <= as_of_h
        x = {}
        for kind, names in self.features.items():
            x[kind] = _aggregate(
                self.rows[kind],
                n_t,
                self.n_nodes(kind),
                names,
                as_of_h,
                complete,
            )
        return LineSnapshot(
            as_of_h=as_of_h,
            x=x,
            actions=self._actions(as_of_h),
            line=self._line(as_of_h),
            adj={pair: self._adj(pair, as_of_h) for pair in self.edges},
            lots=self._lots(as_of_h),
        )

    def _actions(self, as_of_h: float) -> dict[str, np.ndarray]:
        n_t = self.n_hours
        out = {
            k: np.zeros((n_t, self.n_nodes(k), len(ACTION_CHANNELS)), np.float32)
            for k in self.features
        }
        acts = self.actions[self.actions["known_h"] <= as_of_h]
        last = min(n_t, int(math.ceil(as_of_h))) if np.isfinite(as_of_h) else n_t
        for row in acts.itertuples(index=False):
            if row.type not in out:
                continue
            end = row.end_h if row.end_known_h <= as_of_h else as_of_h
            lo = int(math.floor(row.start_h))
            hi = min(last, n_t, int(math.ceil(min(end, n_t))))
            if hi > lo:
                out[row.type][lo:hi, row.node, ACTION_CHANNELS.index(row.channel)] = 1
        return out

    def _adj(self, pair: tuple[str, str], as_of_h: float) -> np.ndarray:
        edge = self.edges[pair]
        # Edges after the grid's last hour (late measurements) are outside the graph.
        hour = edge["hour"]
        keep = (edge["known_h"] <= as_of_h) & (hour >= 0) & (hour < self.n_hours)
        n_src, n_dst = self.n_nodes(pair[0]), self.n_nodes(pair[1])
        flat = (edge["hour"][keep] * n_src + edge["src"][keep]) * n_dst + edge["dst"][
            keep
        ]
        counts = np.bincount(
            flat, weights=edge["wafers"][keep], minlength=self.n_hours * n_src * n_dst
        )
        return counts.reshape(self.n_hours, n_src, n_dst).astype(np.float32)

    def _line(self, as_of_h: float) -> np.ndarray:
        """WIP counts and mix shares per hour, exact from released lot events."""
        lots, n_t = self.lots, self.n_hours
        ends = np.arange(n_t) + 1.0

        def count_by(times: pd.Series, weights: np.ndarray | None = None):
            t = times.to_numpy(float)
            ok = np.isfinite(t) & (t <= as_of_h)
            w = np.ones(ok.sum()) if weights is None else weights[ok]
            order = np.argsort(t[ok])
            cum = np.concatenate([[0.0], np.cumsum(w[order])])
            return cum[np.searchsorted(t[ok][order], ends, side="right")]

        wafers = np.full(len(lots), float(self.refs.wafers_per_lot))
        started = count_by(lots["start_h"])
        dep_out = count_by(lots["dep_out_h"])
        etch_out = count_by(lots["etch_out_h"])
        sorted_ = count_by(lots["sort_h"], wafers)
        cols = [
            np.diff(np.concatenate([[0.0], started])),
            started - dep_out,
            dep_out - etch_out,
            count_by(lots["etch_out_h"], wafers) - sorted_,
        ]
        family = lots["product"].map(product_family)
        start = lots["start_h"]
        window = count_by(start) - count_by(start + SHARE_WINDOW_H)
        for value, column in [(p, family) for p in self.refs.products] + [
            (s, lots["supplier"]) for s in self.refs.suppliers
        ]:
            mine = count_by(start.where(column == value))
            mine = mine - count_by((start + SHARE_WINDOW_H).where(column == value))
            cols.append(np.divide(mine, window, out=np.zeros(n_t), where=window > 0))
        line = np.column_stack(cols).astype(np.float32)
        line[ends > as_of_h] = np.nan
        return line

    def _lots(self, as_of_h: float) -> pd.DataFrame:
        lots = self.lots[self.lots["start_h"] <= as_of_h].copy()
        for target in lot_target_names(self.refs):
            lots.loc[lots[f"{target}_known_h"] > as_of_h, target] = np.nan
        dep_unknown = ~(lots["dep_out_h"] <= as_of_h)
        etch_unknown = ~(lots["etch_out_h"] <= as_of_h)
        lots.loc[dep_unknown, ["dep_node"]] = -1
        lots.loc[dep_unknown, ["dep_out_h"]] = np.nan
        if "litho_node" in lots.columns:
            litho_unknown = ~(lots["litho_out_h"] <= as_of_h)
            lots.loc[litho_unknown, ["litho_node"]] = -1
            lots.loc[litho_unknown, ["litho_in_h", "litho_out_h"]] = np.nan
        lots.loc[etch_unknown, ["etch_node"]] = -1
        lots.loc[etch_unknown, ["etch_in_h", "etch_out_h"]] = np.nan
        lots.loc[~(lots["sort_h"] <= as_of_h), "sort_h"] = np.nan
        return lots.reset_index(drop=True)


def _aggregate(
    rows: Rows,
    n_t: int,
    n_nodes: int,
    names: tuple[str, ...],
    as_of_h: float,
    complete: np.ndarray,
) -> np.ndarray:
    """Cell means (or counts) of rows known by ``as_of_h``, hours x nodes x features."""
    n_f = len(names)
    keep = rows.known_h <= as_of_h
    flat = (rows.hour[keep] * n_nodes + rows.node[keep]) * n_f + rows.feat[keep]
    size = n_t * n_nodes * n_f
    counts = np.bincount(flat, minlength=size).reshape(n_t, n_nodes, n_f)
    sums = np.bincount(flat, weights=rows.value[keep], minlength=size).reshape(
        n_t, n_nodes, n_f
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    for j, name in enumerate(names):
        if name in COUNT_FEATURES:
            out[:, :, j] = np.where(complete[:, None], counts[:, :, j], np.nan)
    return out.astype(np.float32)


# ------------------------------------------------------------------ extraction
def _starts(history: pd.DataFrame) -> pd.DataFrame:
    if history.empty:
        return pd.DataFrame(columns=["lot_id", "product", "supplier", "start_h"])
    starts = history[history["step"] == "start"]
    return starts.rename(columns={"track_in_h": "start_h"})[
        ["lot_id", "product", "supplier", "start_h", "known_at_h"]
    ]


def entity_table(data: Released, has_litho: bool | None = None) -> pd.DataFrame:
    """Entities of the line from released data, with their type and group."""
    history, sensor = data.table("lot_history"), data.table("sensor")
    maint, met, litho = (
        data.table("maintenance"),
        data.table("metrology"),
        data.table("litho"),
    )
    if has_litho is None:
        has_litho = not litho.empty
    etch_rows = history[history["step"] == "etch"] if len(history) else history
    chambers = pd.concat(
        [
            etch_rows[["chamber_id", "tool_id"]] if len(etch_rows) else None,
            sensor[["chamber_id", "tool_id"]] if len(sensor) else None,
        ]
    ).drop_duplicates("chamber_id")
    dep = (
        set(history.loc[history["step"] == "dep", "tool_id"]) if len(history) else set()
    )
    if len(maint):
        dep |= set(maint.loc[maint["kind"] == "pm", "tool_id"])
    mets = set(met["metrology_tool_id"]) if len(met) else set()
    rows = [(d, "dep", d) for d in sorted(dep)]
    if has_litho:
        scanners = set(litho["scanner_id"]) if len(litho) else set()
        if len(history):
            scanners |= set(history.loc[history["step"] == "litho", "chamber_id"])
        rows += [(s, "litho", s) for s in sorted(scanners) if s]
    rows += [
        (c, "etch", t)
        for c, t in sorted(
            zip(chambers["chamber_id"], chambers["tool_id"], strict=True)
        )
    ]
    rows += [(m, "met", m) for m in sorted(mets)]
    table = pd.DataFrame(rows, columns=["released_id", "type", "group"])
    table["node"] = table.groupby("type").cumcount()
    return table[["released_id", "type", "node", "group"]]


def feature_names(refs: Refs) -> dict[str, tuple[str, ...]]:
    """Feature names per entity type."""
    if not refs.has_litho:
        return {
            "dep": ("film_dev_um", "processed", "queue_lots"),
            "etch": (*refs.sensors, *OUTCOME_FEATURES, "processed", "queue_lots"),
            "met": ("depth_dev", "film_dev_um", "processed"),
        }
    return {
        "dep": ("film_dev_um", "processed", "queue_lots"),
        "litho": (*refs.litho_sensors, "cd_dev", "processed", "queue_lots"),
        "etch": (*refs.sensors, *OUTCOME_FEATURES, "processed", "queue_lots"),
        "met": ("depth_dev", "film_dev_um", "cd_dev", "processed"),
    }


class _RowBuilder:
    def __init__(self, names: tuple[str, ...]) -> None:
        self.names = names
        self.parts: list[tuple[np.ndarray, ...]] = []

    def add(self, hour, node, name: str, value, known) -> None:
        hour, node = np.asarray(hour, float), np.asarray(node, float)
        ok = (
            np.isfinite(hour)
            & np.isfinite(node)
            & np.isfinite(np.asarray(value, float))
        )
        n = int(ok.sum())
        if n == 0:
            return
        self.parts.append(
            (
                np.floor(hour[ok]).astype(np.int64),
                node[ok].astype(np.int64),
                np.full(n, self.names.index(name), np.int64),
                np.asarray(value, float)[ok],
                np.asarray(known, float)[ok],
            )
        )

    def build(self, n_hours: int) -> Rows:
        if not self.parts:
            empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0)
            return Rows(empty_i, empty_i, empty_i, empty_f, empty_f)
        cols = [np.concatenate(c) for c in zip(*self.parts, strict=True)]
        keep = (cols[0] >= 0) & (cols[0] < n_hours)
        return Rows(*(c[keep] for c in cols))


def _queue_rows(
    builder: _RowBuilder, steps: pd.DataFrame, node_of: dict[str, int], key: str
) -> None:
    """One row per (lot, hour waited) at the tool it waited for; known at move-out."""
    ready = (steps["track_in_h"] - steps["queue_wait_h"]).to_numpy(float)
    track_in = steps["track_in_h"].to_numpy(float)
    lo = np.floor(ready).astype(int)
    hi = np.floor(track_in).astype(int)
    waited = steps["queue_wait_h"].to_numpy(float) > 0
    n_hours = np.where(waited, hi - lo + 1, 0)
    if n_hours.sum() == 0:
        return
    idx = np.repeat(np.arange(len(steps)), n_hours)
    offset = np.arange(n_hours.sum()) - np.repeat(np.cumsum(n_hours) - n_hours, n_hours)
    nodes = steps[key].map(node_of).to_numpy()
    builder.add(
        lo[idx] + offset,
        nodes[idx],
        "queue_lots",
        np.ones(len(idx)),
        steps["known_at_h"].to_numpy(float)[idx],
    )


def extract_line(data: Released, refs: Refs, n_hours: int | None = None) -> LineEpisode:
    """Build the hourly line graph of one episode from its released tables.

    Args:
        data: Released view (anything not released is never touched).
        refs: Training-pool references from :func:`fit_refs`.
        n_hours: Grid length, hours (default: through the last lot start).

    Returns:
        The episode as a :class:`LineEpisode`.
    """
    history = data.table("lot_history")
    sensor, met = data.table("sensor"), data.table("metrology")
    defect, sort = data.table("defect"), data.table("sort")
    maint, litho_df = data.table("maintenance"), data.table("litho")
    entities = entity_table(data, has_litho=refs.has_litho)
    node_of = {
        kind: dict(zip(group["released_id"], group["node"], strict=True))
        for kind, group in entities.groupby("type")
    }
    names = feature_names(refs)
    for kind in names:
        node_of.setdefault(kind, {})
    starts = _starts(history)
    if n_hours is None:
        n_hours = int(math.ceil(starts["start_h"].max())) + 1 if len(starts) else 1
    builders = {k: _RowBuilder(v) for k, v in names.items()}
    dep_steps = history[history["step"] == "dep"]
    litho_steps = history[history["step"] == "litho"]
    etch_steps = history[history["step"] == "etch"]

    # Wafer-level context: etch chamber, hour and product; dep tool and dep hour.
    wafers = sensor[["wafer_uid", "lot_id", "slot", "chamber_id", "product", "end_h"]]
    wafers = wafers.assign(
        etch_node=wafers["chamber_id"].map(node_of["etch"]),
        family=wafers["product"].map(product_family),
    )
    lot_dep = dep_steps.set_index("lot_id")
    lot_size = refs.wafers_per_lot

    def dep_time(lot_ids: pd.Series, slots: pd.Series) -> np.ndarray:
        track_in = lot_ids.map(lot_dep["track_in_h"]).to_numpy(float)
        move_out = lot_ids.map(lot_dep["move_out_h"]).to_numpy(float)
        return track_in + slots.to_numpy(float) * (move_out - track_in) / lot_size

    # Etch chambers: sensors and throughput, known in real time.
    etch, nodes = builders["etch"], wafers["etch_node"].to_numpy()
    known = sensor["known_at_h"].to_numpy(float)
    for name in refs.sensors:
        etch.add(wafers["end_h"], nodes, name, sensor[name].to_numpy(float), known)
    etch.add(wafers["end_h"], nodes, "processed", np.ones(len(wafers)), known)
    _queue_rows(etch, etch_steps, node_of["etch"], "chamber_id")

    # Delayed outcomes, filed at the hour the wafer was etched.
    depth = met[met["kind"] == "etch_depth"].merge(
        wafers[["wafer_uid", "etch_node", "end_h", "family"]], on="wafer_uid"
    )
    ref_depth = depth["family"].map(refs.product_depth_um).to_numpy(float)
    depth = depth.assign(depth_dev=depth["mean_um"].to_numpy(float) / ref_depth - 1.0)
    etch.add(
        depth["end_h"], depth["etch_node"], "depth_dev", depth["depth_dev"],
        depth["known_at_h"],
    )  # fmt: skip
    if len(defect):
        maps = np.stack([decode_wafer_map(b, MAP_SIZE) for b in defect["map_packed"]])
        rings = polar_features(maps)[:, ::9][:, :RADIAL_BINS]
        defect_feats = pd.DataFrame(rings, columns=list(RING_FEATURES))
        defect_feats["defect_count"] = defect["defect_count"].to_numpy(float)
        defect_feats["wafer_uid"] = defect["wafer_uid"].to_numpy()
        defect_feats["known_at_h"] = defect["known_at_h"].to_numpy(float)
        defect_feats = defect_feats.merge(
            wafers[["wafer_uid", "etch_node", "end_h"]], on="wafer_uid"
        )
        for name in DEFECT_FEATURES:
            etch.add(
                defect_feats["end_h"], defect_feats["etch_node"], name,
                defect_feats[name], defect_feats["known_at_h"],
            )  # fmt: skip
    else:
        defect_feats = pd.DataFrame(
            columns=["wafer_uid", *DEFECT_FEATURES, "known_at_h"]
        )
    sorted_ = sort.merge(wafers[["wafer_uid", "etch_node", "end_h"]], on="wafer_uid")
    fail = 1.0 - sorted_["pass"].to_numpy(float) if len(sorted_) else np.zeros(0)
    etch.add(
        sorted_["end_h"], sorted_["etch_node"], "die_yield", sorted_["die_yield"],
        sorted_["known_at_h"],
    )  # fmt: skip
    etch.add(
        sorted_["end_h"], sorted_["etch_node"], "fail", fail, sorted_["known_at_h"]
    )

    # Deposition tools: wafers deposited (known at move-out), queue, film metrology.
    dep = builders["dep"]
    if len(dep_steps):
        slots = np.tile(np.arange(1, lot_size + 1), len(dep_steps))
        lot_ids = pd.Series(np.repeat(dep_steps["lot_id"].to_numpy(), lot_size))
        dep.add(
            dep_time(lot_ids, pd.Series(slots)),
            lot_ids.map(lot_dep["tool_id"]).map(node_of["dep"]).to_numpy(),
            "processed",
            np.ones(len(slots)),
            np.repeat(dep_steps["known_at_h"].to_numpy(float), lot_size),
        )
    _queue_rows(dep, dep_steps, node_of["dep"], "tool_id")
    film = met[met["kind"] == "film"].merge(starts[["lot_id", "supplier"]], on="lot_id")
    film = film.assign(
        slot=film["wafer_uid"].str.split(".").str[-1].astype(int),
        film_dev_um=film["mean_um"].to_numpy(float)
        - film["supplier"].map(refs.supplier_film_um).to_numpy(float),
        dep_node=film["lot_id"].map(lot_dep["tool_id"]).map(node_of["dep"]),
    )
    dep.add(
        dep_time(film["lot_id"], film["slot"]), film["dep_node"], "film_dev_um",
        film["film_dev_um"], film["known_at_h"],
    )  # fmt: skip

    # Metrology tools: readings by measurement hour, plus optional litho scanners.
    cd = pd.DataFrame(
        columns=[
            "wafer_uid",
            "lot_id",
            "metrology_tool_id",
            "requested",
            "measured_h",
            "known_at_h",
            "litho_node",
            "cd_dev",
        ]
    )
    if refs.has_litho:
        litho_b = builders["litho"]
        if len(litho_df):
            end_col = "end_h" if "end_h" in litho_df.columns else "known_at_h"
            l_prod = (
                litho_df["product"]
                if "product" in litho_df.columns
                else litho_df["lot_id"].map(starts.set_index("lot_id")["product"])
            )
            lw = pd.DataFrame(
                {
                    "wafer_uid": litho_df["wafer_uid"].to_numpy(),
                    "lot_id": litho_df["lot_id"].to_numpy(),
                    "end_h": litho_df[end_col].to_numpy(float),
                    "litho_node": litho_df["scanner_id"]
                    .map(node_of["litho"])
                    .to_numpy(),
                    "family": l_prod.map(product_family).to_numpy(),
                }
            )
            l_known = litho_df["known_at_h"].to_numpy(float)
            for name in refs.litho_sensors:
                if name in litho_df.columns:
                    litho_b.add(
                        lw["end_h"], lw["litho_node"], name,
                        litho_df[name].to_numpy(float), l_known,
                    )  # fmt: skip
            litho_b.add(
                lw["end_h"], lw["litho_node"], "processed", np.ones(len(lw)), l_known
            )
            cd = met[met["kind"] == "adi_cd"].merge(
                lw[["wafer_uid", "litho_node", "end_h", "family"]], on="wafer_uid"
            )
            default_cd = float(np.median(list(refs.product_cd_um.values())))
            ref_cd = (
                cd["family"].map(refs.product_cd_um).fillna(default_cd).to_numpy(float)
            )
            cd = cd.assign(cd_dev=cd["mean_um"].to_numpy(float) / ref_cd - 1.0)
            litho_b.add(
                cd["end_h"], cd["litho_node"], "cd_dev", cd["cd_dev"], cd["known_at_h"]
            )
        _queue_rows(litho_b, litho_steps, node_of["litho"], "chamber_id")

    meter = builders["met"]
    met_frames: list[tuple[pd.DataFrame, str]] = [
        (depth, "depth_dev"),
        (film, "film_dev_um"),
    ]
    if refs.has_litho:
        met_frames.append((cd, "cd_dev"))
    for frame, name in met_frames:
        nodes_m = frame["metrology_tool_id"].map(node_of["met"]).to_numpy()
        meter.add(frame["measured_h"], nodes_m, name, frame[name], frame["known_at_h"])
        meter.add(
            frame["measured_h"], nodes_m, "processed", np.ones(len(frame)),
            frame["known_at_h"],
        )  # fmt: skip

    edges = _edges(
        dep_steps,
        litho_steps,
        etch_steps,
        depth,
        film,
        cd,
        node_of,
        lot_size,
        refs.has_litho,
    )
    lots = _lot_table(
        starts,
        dep_steps,
        litho_steps,
        etch_steps,
        node_of,
        film,
        cd,
        depth,
        defect_feats,
        sort,
        refs.has_litho,
    )
    line_names = (
        *LINE_COUNTS,
        *(f"share_{p}" for p in refs.products),
        *(f"share_{s}" for s in refs.suppliers),
    )
    return LineEpisode(
        n_hours=n_hours,
        entities=entities,
        features=names,
        rows={k: b.build(n_hours) for k, b in builders.items()},
        actions=_action_intervals(maint, entities),
        edges=edges,
        lots=lots,
        line_names=line_names,
        refs=refs,
    )


def _edges(
    dep_steps,
    litho_steps,
    etch_steps,
    depth,
    film,
    cd,
    node_of,
    lot_size,
    has_litho: bool,
) -> dict:
    """Wafer flows between entities per hour, known when the route was released."""
    route = etch_steps.merge(
        dep_steps[["lot_id", "tool_id", "move_out_h"]],
        on="lot_id",
        suffixes=("", "_dep"),
    )
    out = {
        ("dep", "etch"): {
            "hour": np.floor(route["move_out_h_dep"].to_numpy(float)).astype(np.int64),
            "src": route["tool_id_dep"].map(node_of["dep"]).to_numpy(np.int64),
            "dst": route["chamber_id"].map(node_of["etch"]).to_numpy(np.int64),
            "wafers": np.full(len(route), float(lot_size)),
            "known_h": route["known_at_h"].to_numpy(float),
        }
    }
    if has_litho:
        dl = litho_steps.merge(
            dep_steps[["lot_id", "tool_id", "move_out_h"]],
            on="lot_id",
            suffixes=("", "_dep"),
        )
        le = etch_steps.merge(
            litho_steps[["lot_id", "chamber_id", "move_out_h"]],
            on="lot_id",
            suffixes=("", "_litho"),
        )
        out[("dep", "litho")] = {
            "hour": np.floor(dl["move_out_h_dep"].to_numpy(float)).astype(np.int64),
            "src": dl["tool_id_dep"].map(node_of["dep"]).to_numpy(np.int64),
            "dst": dl["chamber_id"].map(node_of["litho"]).to_numpy(np.int64),
            "wafers": np.full(len(dl), float(lot_size)),
            "known_h": dl["known_at_h"].to_numpy(float),
        }
        out[("litho", "etch")] = {
            "hour": np.floor(le["move_out_h_litho"].to_numpy(float)).astype(np.int64),
            "src": le["chamber_id_litho"].map(node_of["litho"]).to_numpy(np.int64),
            "dst": le["chamber_id"].map(node_of["etch"]).to_numpy(np.int64),
            "wafers": np.full(len(le), float(lot_size)),
            "known_h": le["known_at_h"].to_numpy(float),
        }
    met_edges: list[tuple[tuple[str, str], pd.DataFrame, str]] = [
        (("etch", "met"), depth, "etch_node"),
        (("dep", "met"), film, "dep_node"),
    ]
    if has_litho:
        met_edges.append((("litho", "met"), cd, "litho_node"))
    for pair, frame, src in met_edges:
        ok = frame[src].notna() & frame["metrology_tool_id"].isin(node_of["met"])
        frame = frame[ok]
        out[pair] = {
            "hour": np.floor(frame["measured_h"].to_numpy(float)).astype(np.int64),
            "src": frame[src].to_numpy(np.int64),
            "dst": frame["metrology_tool_id"].map(node_of["met"]).to_numpy(np.int64),
            "wafers": np.ones(len(frame)),
            "known_h": frame["known_at_h"].to_numpy(float),
        }
    return out


def _lot_table(
    starts,
    dep_steps,
    litho_steps,
    etch_steps,
    node_of,
    film,
    cd,
    depth,
    defect_feats,
    sort,
    has_litho: bool,
) -> pd.DataFrame:
    """Lot paths and lot-mean outcome targets with the time each became known.

    Targets use only scheduled measurements (not engineer requests), which each
    arrive in one release per lot.
    """
    lots = starts[["lot_id", "product", "supplier", "start_h"]].copy()
    dep = dep_steps.set_index("lot_id")
    etch = etch_steps.set_index("lot_id")
    lots["dep_node"] = lots["lot_id"].map(dep["tool_id"]).map(node_of["dep"])
    lots["dep_out_h"] = lots["lot_id"].map(dep["move_out_h"])
    if has_litho:
        litho = litho_steps.set_index("lot_id")
        lots["litho_node"] = (
            lots["lot_id"].map(litho["chamber_id"]).map(node_of["litho"])
        )
        lots["litho_in_h"] = lots["lot_id"].map(litho["track_in_h"])
        lots["litho_out_h"] = lots["lot_id"].map(litho["move_out_h"])
        lots["litho_node"] = lots["litho_node"].fillna(-1).astype(int)
    lots["etch_node"] = lots["lot_id"].map(etch["chamber_id"]).map(node_of["etch"])
    lots["etch_in_h"] = lots["lot_id"].map(etch["track_in_h"])
    lots["etch_out_h"] = lots["lot_id"].map(etch["move_out_h"])
    lots[["dep_node", "etch_node"]] = (
        lots[["dep_node", "etch_node"]].fillna(-1).astype(int)
    )
    sort = sort.assign(
        lot_id=sort["wafer_uid"].str.rsplit(".", n=1).str[0],
        fail=1.0 - sort["pass"].astype(float),
    )
    defect_feats = defect_feats.assign(
        lot_id=defect_feats["wafer_uid"].astype(str).str.rsplit(".", n=1).str[0]
    )
    sources = [(film[~film["requested"]], ("film_dev_um",))]
    if has_litho:
        sources.append((cd[~cd["requested"]], ("cd_dev",)))
    sources += [
        (depth[~depth["requested"]], ("depth_dev",)),
        (defect_feats, DEFECT_FEATURES),
        (sort, ("die_yield", "fail")),
    ]
    for frame, targets in sources:
        grouped = frame.groupby("lot_id")
        known = grouped["known_at_h"].max()
        for target in targets:
            lots[target] = lots["lot_id"].map(grouped[target].mean().astype(float))
            lots[f"{target}_known_h"] = lots["lot_id"].map(known).fillna(math.inf)
    lots["sort_h"] = lots["lot_id"].map(sort.groupby("lot_id")["known_at_h"].max())
    return lots.reset_index(drop=True)


def _action_intervals(maint: pd.DataFrame, entities: pd.DataFrame) -> pd.DataFrame:
    """Maintenance-log intervals per entity and action channel."""
    columns = ["type", "node", "channel", "start_h", "end_h", "known_h", "end_known_h"]
    if maint.empty:
        return pd.DataFrame(columns=columns)
    where = entities.set_index("released_id")
    rows = []
    for (entity, channel), group in maint.groupby(
        [maint["chamber_id"], maint["kind"].map(MAINT_CHANNEL | END_KINDS)]
    ):
        if entity not in where.index:
            continue
        kind, node = where.loc[entity, "type"], int(where.loc[entity, "node"])
        group = group.sort_values("start_h", kind="stable")
        ends = group[group["kind"].isin(END_KINDS)]
        for m in group[~group["kind"].isin(END_KINDS)].itertuples(index=False):
            end, end_known = m.end_h, m.known_at_h
            if not np.isfinite(end):
                later = ends[ends["start_h"] >= m.start_h]
                end, end_known = (
                    (later["start_h"].iloc[0], later["known_at_h"].iloc[0])
                    if len(later)
                    else (math.inf, math.inf)
                )
            rows.append((kind, node, channel, m.start_h, end, m.known_at_h, end_known))
    return pd.DataFrame(rows, columns=columns)


# --------------------------------------------------------------------- scaling
@dataclass
class Scaler:
    """Fixed per-feature centre and spread from the training pool.

    Mean features become ``(x - centre) / spread``; count features become
    ``log1p(count) / spread``. Values are dicts so the scaler saves as JSON.
    """

    centre: dict[str, list[float]]
    spread: dict[str, list[float]]

    def transform(self, snap: LineSnapshot, features: dict) -> dict[str, np.ndarray]:
        """Scaled node features per type (NaN stays NaN; the model masks it)."""
        out = {}
        for kind, x in snap.x.items():
            is_count = np.array([n in COUNT_FEATURES for n in features[kind]])
            centre = np.asarray(self.centre[kind], np.float32)
            spread = np.asarray(self.spread[kind], np.float32)
            with np.errstate(invalid="ignore"):
                scaled = np.where(is_count, np.log1p(x), x - centre) / spread
            out[kind] = scaled.astype(np.float32)
        return out

    def transform_line(self, line: np.ndarray) -> np.ndarray:
        """Scaled line features."""
        centre = np.asarray(self.centre["line"], np.float32)
        return ((line - centre) / np.asarray(self.spread["line"], np.float32)).astype(
            np.float32
        )

    def transform_lots(self, lots: pd.DataFrame) -> np.ndarray:
        """Scaled lot targets, lots x lot targets (NaN where unknown)."""
        cols = (
            ("film_dev_um", "cd_dev", *OUTCOME_FEATURES)
            if "cd_dev" in lots.columns
            and len(self.centre["lots"]) == len(LOT_TARGETS) + 1
            else LOT_TARGETS
        )
        values = lots[list(cols)].to_numpy(np.float32)
        centre = np.asarray(self.centre["lots"], np.float32)
        return (values - centre) / np.asarray(self.spread["lots"], np.float32)

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready copy."""
        return {"centre": self.centre, "spread": self.spread}


def fit_scaler(episodes: list[LineEpisode]) -> Scaler:
    """Centre and spread of every feature over the full training episodes.

    Raises:
        ValueError: If no training episode was given.
    """
    if not episodes:
        raise ValueError("fit_scaler needs at least one training episode")
    snaps = [e.snapshot() for e in episodes]
    features = episodes[0].features
    centre: dict[str, list[float]] = {}
    spread: dict[str, list[float]] = {}
    for kind, names in features.items():
        stacked = np.concatenate([s.x[kind].reshape(-1, len(names)) for s in snaps])
        c, sd = [], []
        for j, name in enumerate(names):
            column = stacked[:, j]
            column = column[np.isfinite(column)]
            if name in COUNT_FEATURES:
                column = np.log1p(column)
                c.append(0.0)
                sd.append(_safe_sd(np.sqrt(np.mean(column**2)) if len(column) else 1))
            else:
                c.append(float(np.mean(column)) if len(column) else 0.0)
                sd.append(_safe_sd(np.std(column) if len(column) else 1.0))
        centre[kind], spread[kind] = c, sd
    line = np.concatenate([s.line for s in snaps])
    centre["line"] = np.nanmean(line, axis=0).astype(float).tolist()
    spread["line"] = [_safe_sd(v) for v in np.nanstd(line, axis=0)]
    targets = list(lot_target_names(episodes[0].refs))
    lots = pd.concat([s.lots for s in snaps])[targets].to_numpy(float)
    centre["lots"] = np.nanmean(lots, axis=0).tolist()
    spread["lots"] = [_safe_sd(v) for v in np.nanstd(lots, axis=0)]
    return Scaler(centre, spread)


def _safe_sd(value: float) -> float:
    """A spread that never divides by zero (a constant feature keeps unit scale)."""
    value = float(value)
    return value if np.isfinite(value) and value > 1e-9 else 1.0
