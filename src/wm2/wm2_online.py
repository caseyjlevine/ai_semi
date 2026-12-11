"""WM2 learning during the run: fitted only on data released so far.

World models learn during the run, not from a pool of earlier episodes.
At simulated time t, everything WM2 uses comes from this run's data released before t
(or, with ``learning_start = carried``, from what an earlier run learned the same way).

- **References and scaling** start empty. Each reference (a product family's median
  etch depth, a supplier's median film) and each scaler entry is fixed the first time
  ``min_ref_values`` released values exist for it, then never changes, so warm starts
  always see one scale. Until then the feature contributes no events.
- **Vocabulary.** Product families and suppliers join in the order they get a
  reference. A new one starts from the ``other`` embedding row, which is what the
  model used for it before.
- **Refits** are warm-started from the previous weights and optimizer state, a short
  fixed number of steps on windows drawn from the released history. Windows may start
  before hour 0 (padded, with the state starting from zero at hour 0, as at
  prediction) and end at the last released hour.
- **History.** Every refit's state is kept, so a prediction at time t uses the latest
  refit at or before t.

The pool-trained model stays available as the oracle level (``oracle_pretrained``,
scripts/train_wm2.py); nothing here opens the pool or fitted files.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import time
import tomllib
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from wm2.tables import Released
from wm2.wm2_data import (
    COUNT_FEATURES,
    LineEpisode,
    Refs,
    Scaler,
    _safe_sd,
    _starts,
    extract_line,
    lot_target_names,
    product_family,
)
from wm2.wm2_events import OTHER, EpisodeTensors, build_tensors, input_sizes
from wm2.wm2_gauge import debias_metrology, estimate_gauge_bias
from wm2.wm2_model import WM2Config, build_net, cutoff_bounds, train_member
from wm2.wm2_predict import WM2Predictor

WM2_MODEL_CONFIG = Path(__file__).resolve().parent / "configs" / "wm2_model.toml"


@dataclass(frozen=True)
class OnlineConfig:
    """In-run fitting settings (``configs/wm2_model.toml [online]``).

    Attributes:
        first_refit_h: Earliest refit, hours into the run.
        refit_every_h: Hours between refits.
        steps_per_refit: Optimizer steps per member per warm-started refit.
        cold_steps: Steps of a member's first fit (no earlier weights).
        data_only_steps: Steps of the first fit of a ``data_only`` restart, which
            trains fresh weights on all earlier logs at once.
        members: Ensemble size.
        min_filter_h: Fewest filtering hours before a training cutoff.
        min_rollout_h: Fewest rollout hours after a training cutoff.
        min_ref_values: Released values a reference or scaler entry needs before it
            is fixed.
        seed: Base seed; refit k of member i trains with seed ``seed + 1000 k + i``.
    """

    first_refit_h: float = 48.0
    refit_every_h: float = 24.0
    steps_per_refit: int = 50
    cold_steps: int = 200
    data_only_steps: int = 1500
    members: int = 3
    min_filter_h: int = 24
    min_rollout_h: int = 24
    min_ref_values: int = 20
    seed: int = 0

    @classmethod
    def load(cls, path: Path = WM2_MODEL_CONFIG) -> OnlineConfig:
        """The ``[online]`` table of the WM2 model config."""
        with Path(path).open("rb") as handle:
            return cls(**tomllib.load(handle)["online"])


# ------------------------------------------------------------ references
def grow_refs(data: Released, old: Refs | None, min_values: int) -> Refs | None:
    """References from released data, keeping every reference already fixed.

    Args:
        data: Released view at the refit time.
        old: References fixed so far (``None`` at the start of a run).
        min_values: Readings a family or supplier needs before its reference is set.

    Returns:
        The grown references, or ``old`` if there is still no etch-depth or film
        reference at all.
    """
    sensor, met = data.table("sensor"), data.table("metrology")
    litho = data.table("litho")
    if sensor.empty or met.empty:
        return old
    starts = _starts(data.table("lot_history"))
    depth = dict(old.product_depth_um) if old else {}
    film = dict(old.supplier_film_um) if old else {}
    cd = dict(old.product_cd_um) if old else {}
    etch = met[met["kind"] == "etch_depth"].merge(
        sensor[["wafer_uid", "product"]], on="wafer_uid"
    )
    by_family = etch.groupby(etch["product"].map(product_family))["mean_um"]
    new_products = _new_medians(depth, by_family, min_values)
    dep = met[met["kind"] == "film"].merge(starts[["lot_id", "supplier"]], on="lot_id")
    new_suppliers = _new_medians(film, dep.groupby("supplier")["mean_um"], min_values)
    litho_sensors = old.litho_sensors if old else ()
    if not litho.empty:
        if not litho_sensors:
            litho_sensors = tuple(c for c in litho.columns if c.endswith("_mean"))
        adi = met[met["kind"] == "adi_cd"]
        if len(adi):
            if "product" in litho.columns:
                adi = adi.merge(litho[["wafer_uid", "product"]], on="wafer_uid")
            else:
                adi = adi.merge(starts[["lot_id", "product"]], on="lot_id")
            _new_medians(
                cd,
                adi.groupby(adi["product"].map(product_family))["mean_um"],
                min_values,
            )
    if not depth or not film or (not litho.empty and not cd):
        return old
    return Refs(
        product_depth_um=depth,
        supplier_film_um=film,
        sensors=old.sensors
        if old
        else tuple(c for c in sensor.columns if c.endswith("_mean")),
        products=(old.products if old else ()) + tuple(new_products),
        suppliers=(old.suppliers if old else ()) + tuple(new_suppliers),
        wafers_per_lot=old.wafers_per_lot if old else int(sensor["slot"].max()),
        product_cd_um=cd,
        litho_sensors=litho_sensors,
    )


def _new_medians(fixed: dict[str, float], groups, min_values: int) -> list[str]:
    """Add the median of every group not yet fixed that has enough values."""
    added = []
    for key, values in groups:
        key = str(key)
        if key not in fixed and len(values) >= min_values:
            fixed[key] = float(values.median())
            added.append(key)
    return sorted(added)


# ----------------------------------------------------------------- scaling
def grow_scaler(line: LineEpisode, old: Scaler | None, min_values: int) -> Scaler:
    """Scaler entries from released data; entries already fixed never change.

    An entry with fewer than ``min_values`` finite values stays NaN (its feature
    contributes no events). Line features are not model inputs and are refitted.

    Args:
        line: The run's line graph built from data released by the refit time.
        old: The scaler so far (``None`` at the start of a run).
        min_values: Values an entry needs before it is fixed.

    Returns:
        The grown :class:`~wm2.wm2_data.Scaler`.
    """
    snap = line.snapshot()
    centre: dict[str, list[float]] = {}
    spread: dict[str, list[float]] = {}
    for kind, names in line.features.items():
        stacked = snap.x[kind].reshape(-1, len(names))
        columns = [stacked[:, j] for j in range(len(names))]
        centre[kind], spread[kind] = _grow_entries(
            names, columns, old, kind, min_values
        )
    targets = lot_target_names(line.refs)
    lots = snap.lots[list(targets)].to_numpy(float)
    centre["lots"], spread["lots"] = _grow_entries(
        targets, [lots[:, j] for j in range(len(targets))], old, "lots",
        min_values,
    )  # fmt: skip
    with warnings.catch_warnings():  # an all-NaN line column is expected early on
        warnings.simplefilter("ignore", RuntimeWarning)
        centre["line"] = np.nan_to_num(np.nanmean(snap.line, axis=0)).tolist()
        spread["line"] = [_safe_sd(v) for v in np.nanstd(snap.line, axis=0)]
    return Scaler(centre, spread)


def _grow_entries(names, columns, old: Scaler | None, kind: str, min_values: int):
    c_old = old.centre.get(kind) if old else None
    s_old = old.spread.get(kind) if old else None
    centre, spread = [], []
    for j, (name, column) in enumerate(zip(names, columns, strict=True)):
        if c_old is not None and np.isfinite(c_old[j]) and np.isfinite(s_old[j]):
            centre.append(c_old[j])
            spread.append(s_old[j])
            continue
        column = column[np.isfinite(column)]
        if len(column) < min_values:
            centre.append(math.nan)
            spread.append(math.nan)
        elif name in COUNT_FEATURES:
            centre.append(0.0)
            spread.append(_safe_sd(np.sqrt(np.mean(np.log1p(column) ** 2))))
        else:
            centre.append(float(np.mean(column)))
            spread.append(_safe_sd(np.std(column)))
    return centre, spread


# --------------------------------------------------------------- vocabulary
def remap_rows(weight, old_names: tuple[str, ...], new_names: tuple[str, ...]):
    """Embedding rows reordered to ``new_names``; a new name copies ``other``'s row.

    Raises:
        ValueError: If a name was dropped (the vocabulary only grows).
    """
    import torch

    missing = set(old_names) - set(new_names)
    if missing:
        raise ValueError(f"vocabulary only grows; {sorted(missing)} disappeared")
    other = old_names.index(OTHER)
    rows = [
        weight[old_names.index(n)] if n in old_names else weight[other]
        for n in new_names
    ]
    return torch.stack(rows).clone()


# ----------------------------------------------------------------- the chain
@dataclass
class Fit:
    """WM2 as fitted at one refit: what a prediction at a later time uses.

    Attributes:
        fitted_at_h: Data horizon, hours: only data known by then was used.
        refs: References at that refit.
        scaler: Scaler at that refit.
        members: Trained members (:func:`~wm2.wm2_model.train_member`).
    """

    fitted_at_h: float
    refs: Refs
    scaler: Scaler
    members: list[dict[str, Any]]

    def depth_scale(self) -> tuple[float, float]:
        """Centre and spread of lot depth deviation (scaler units)."""
        j = lot_target_names(self.refs).index("depth_dev")
        return self.scaler.centre["lots"][j], self.scaler.spread["lots"][j]

    def cd_scale(self) -> tuple[float, float] | None:
        """Centre and spread of lot ADI CD deviation (scaler units), when tracked."""
        if not self.refs.has_litho:
            return None
        j = lot_target_names(self.refs).index("cd_dev")
        return self.scaler.centre["lots"][j], self.scaler.spread["lots"][j]


@dataclass
class OnlineWM2:
    """WM2 refitted during one run (or carried from an earlier one).

    Args:
        model: Model hyperparameters (``configs/wm2_model.toml [model]``).
        online: In-run fitting settings.
        start_h: Where this model starts on the run's timeline, hours (a fresh model
            at the start of a continued run's second segment). Refits begin
            ``first_refit_h`` after it, and training cutoffs lie after it.
    """

    model: WM2Config
    online: OnlineConfig
    start_h: float = 0.0
    fits: list[Fit] = field(default_factory=list)
    log: list[dict[str, Any]] = field(default_factory=list)
    _optimizers: list[Any] | None = None
    _vocab: tuple[tuple[str, ...], tuple[str, ...]] | None = None

    @property
    def train_cfg(self) -> WM2Config:
        """The model config with the in-run window rules and ensemble size."""
        return dataclasses.replace(
            self.model,
            members=self.online.members,
            min_filter_h=int(self.start_h) + self.online.min_filter_h,
            min_rollout_h=self.online.min_rollout_h,
        )

    @property
    def latest(self) -> Fit | None:
        """The most recent fit."""
        return self.fits[-1] if self.fits else None

    def at(self, as_of_h: float) -> Fit | None:
        """The latest fit made at or before ``as_of_h`` (``None`` if none yet)."""
        best = None
        for fit in self.fits:
            if fit.fitted_at_h <= as_of_h:
                best = fit
        return best

    def due(self, now_h: float) -> bool:
        """Whether a refit is due at ``now_h``."""
        if now_h < self.start_h + self.online.first_refit_h:
            return False
        last = self.latest
        return last is None or now_h - last.fitted_at_h >= self.online.refit_every_h

    def refit(self, data: Released, now_h: float, steps: int | None = None) -> dict:
        """Refit on data released by ``now_h``.

        Args:
            data: The run's released data (cut to ``now_h`` here, so later values
                can never enter).
            now_h: Refit time, hours.
            steps: Steps per member (default: ``cold_steps`` for a first fit, else
                ``steps_per_refit``).

        Returns:
            The log entry: ``now_h``, ``status`` (``fitted`` or why it was skipped),
            ``seconds``, ``steps``, ``skipped_steps``, ``n_sorted_lots`` and the
            vocabulary sizes.
        """
        started = time.time()
        released = data.cut(as_of_h=now_h)
        entry: dict[str, Any] = {"now_h": float(now_h)}
        last = self.latest
        refs = grow_refs(
            released, last.refs if last else None, self.online.min_ref_values
        )
        if refs is None:
            return self._skip(entry, "no etch-depth or film reference yet", started)
        n_hours = int(math.ceil(now_h))
        line = extract_line(released, refs, n_hours)
        scaler = grow_scaler(
            line, last.scaler if last else None, self.online.min_ref_values
        )
        tensors = build_tensors(line, scaler)
        fit = Fit(float(now_h), refs, scaler, [])
        centre, spread = fit.depth_scale()
        if not (np.isfinite(centre) and np.isfinite(spread)):
            return self._skip(entry, "lot depth scale not set yet", started)
        cfg = self.train_cfg
        lo, hi = cutoff_bounds(n_hours, cfg)
        if hi <= lo:
            return self._skip(entry, "too few hours for a training window", started)
        inits = self._warm_starts(tensors)
        n_steps = steps or (
            self.online.steps_per_refit if inits else self.online.cold_steps
        )
        cfg = dataclasses.replace(
            cfg, steps=n_steps, seed=self.online.seed + 1000 * len(self.fits)
        )
        trained = [
            train_member(
                [tensors], [], cfg, i, (centre, spread),
                init=inits[i] if inits else None, keep_optimizer=True,
                cd_scale=fit.cd_scale(),
            )
            for i in range(self.online.members)
        ]  # fmt: skip
        self._optimizers = [t.pop("optimizer") for t in trained]
        self._vocab = (tensors.products, tensors.suppliers)
        fit.members = trained
        self.fits.append(fit)
        sorted_lots = line.snapshot().lots["fail"].notna().sum()
        entry |= {
            "status": "fitted",
            "seconds": round(time.time() - started, 2),
            "steps": n_steps,
            "skipped_steps": int(sum(t["skipped"] for t in trained)),
            "n_sorted_lots": int(sorted_lots),
            "n_products": len(refs.products),
            "n_suppliers": len(refs.suppliers),
        }
        self.log.append(entry)
        return entry

    def _skip(self, entry: dict, why: str, started: float) -> dict:
        entry |= {
            "status": f"skipped: {why}",
            "seconds": round(time.time() - started, 2),
        }
        self.log.append(entry)
        return entry

    def _warm_starts(self, tensors: EpisodeTensors) -> list[dict] | None:
        """Each member's weights (and optimizer, unless the vocabulary grew)."""
        last = self.latest
        if last is None:
            return None
        sizes = input_sizes(tensors)
        if last.members[0]["sizes"] != sizes:
            return None
        products, suppliers = tensors.products, tensors.suppliers
        old_products, old_suppliers = self._vocab or (
            (*last.refs.products, OTHER),
            (*last.refs.suppliers, OTHER),
        )
        grew = (products, suppliers) != (old_products, old_suppliers)
        fresh = (
            build_net(sizes, len(products), len(suppliers), self.train_cfg).state_dict()
            if grew
            else None
        )
        inits = []
        for i, member in enumerate(last.members):
            state = dict(member["state_dict"])
            if grew:
                state["product.weight"] = remap_rows(
                    state["product.weight"], old_products, products
                )
                state["supplier.weight"] = remap_rows(
                    state["supplier.weight"], old_suppliers, suppliers
                )
                for k, v in fresh.items():
                    state.setdefault(k, v.clone())
            optimizer = None
            if not grew and self._optimizers is not None:
                optimizer = self._optimizers[i]
            inits.append({"state_dict": state, "optimizer": optimizer})
        return inits

    # ------------------------------------------------------- carried state
    def state(self) -> dict[str, Any]:
        """Everything a later run needs to continue (``learning_start = carried``)."""
        return {
            "model": dataclasses.asdict(self.model),
            "online": dataclasses.asdict(self.online),
            "start_h": self.start_h,
            "fits": [
                {
                    "fitted_at_h": f.fitted_at_h,
                    "refs": f.refs.as_dict(),
                    "scaler": f.scaler.as_dict(),
                    "members": f.members,
                }
                for f in self.fits
            ],
            "log": self.log,
            "optimizers": self._optimizers,
            "vocab": self._vocab,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> OnlineWM2:
        """Inverse of :meth:`state`."""
        out = cls(
            WM2Config(**state["model"]),
            OnlineConfig(**state["online"]),
            float(state.get("start_h", 0.0)),
        )
        out.fits = [
            Fit(
                f["fitted_at_h"],
                Refs.from_dict(f["refs"]),
                Scaler(f["scaler"]["centre"], f["scaler"]["spread"]),
                f["members"],
            )
            for f in state["fits"]
        ]
        out.log = list(state["log"])
        out._optimizers = state["optimizers"]
        vocab = state["vocab"]
        out._vocab = (tuple(vocab[0]), tuple(vocab[1])) if vocab else None
        return out

    def copy(self) -> OnlineWM2:
        """An independent copy (for branching arms at a segment boundary)."""
        return OnlineWM2.from_state(copy.deepcopy(self.state()))


def wm2_predictor(
    fit: Fit,
    data: Released,
    as_of_h: float,
    *,
    horizon_h: float,
    max_drain_h: float,
    clean_h: float,
    repair_h: float,
    loss_start_prob: float,
    depth_link: dict[str, float] | None = None,
    cd_link: dict[str, float] | None = None,
) -> WM2Predictor:
    """WM2's predictor at ``as_of_h`` from one fit, on data released by then.

    The line is rebuilt from ``data`` cut at ``as_of_h`` with the fit's references and
    scaler, after discounting any detected cross-chamber metrology gauge bias.
    """
    released = data.cut(as_of_h=as_of_h)
    biases = estimate_gauge_bias(released, fit.refs, as_of_h)
    clean_data = debias_metrology(released, biases)
    line = extract_line(clean_data, fit.refs, int(math.ceil(as_of_h)))
    tensors = build_tensors(line, fit.scaler)
    return WM2Predictor(
        fit.members, line, tensors, horizon_h, max_drain_h, clean_h, repair_h,
        loss_start_prob=loss_start_prob, depth_link=depth_link, cd_link=cd_link,
        gauge_biases=biases,
    )  # fmt: skip
