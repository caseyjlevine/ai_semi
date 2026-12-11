"""WM2's learned parts: per-entity health (A) and the additive lot-outcome head (C).

The model, in parts:

- **A, health.** One deterministic 16-d GRU state per deposition tool and per etch
  chamber, with weights shared by type and no entity identity. A state is updated only
  from its own events (:mod:`wm2.wm2_events`) and drivers (actions, wafers
  processed). No messages pass between health states.
- **C, lot head.** Additive over the lot's path:
  ``z = f_dep(h_dep, age) + f_etch(h_etch, age) + product + supplier + bias``. It gives
  fail (binomial over 25 wafers), depth deviation (Gaussian, scaled) and defects
  (Poisson). Blame for a lot therefore splits between its two entities.
- **Objective.** Filter to a random cutoff, then roll out open loop under the logged
  drivers. Every lot outcome unknown at the cutoff is a target: lots processed before
  the cutoff use the filtered state there (with their age), lots processed in the
  rollout use the rolled-out state. Lots never sorted are masked. Half the windows
  contain a logged hold, reroute or repair.
- **Ensemble** of independently seeded members; the mean is the prediction.

The flow part (B) is :mod:`wm2.wm2_flow`. Wafers lost = B's wafers x C's fail
probability.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from wm2.wm2_events import (
    AGE_SCALE_H,
    EpisodeTensors,
    active_model_types,
    head_targets,
    input_sizes,
    window_inputs,
)

logger = logging.getLogger(__name__)
# Logged interventions (not scheduled cleans) that half the training windows contain.
INTERVENTION_CHANNELS = (0, 1, 3)  # hold, reroute, repair in ACTION_CHANNELS
WAFERS_PER_LOT = 25


@dataclass
class WM2Config:
    """Hyperparameters (``configs/wm2_model.toml``).

    Attributes:
        hidden: Health state size per entity.
        head_hidden: Width of the lot head's per-entity MLPs.
        window_h: Filtering hours before the cutoff.
        rollout_h: Open-loop hours after the cutoff (the ranking horizon).
        lookback_h: Lots processed this long before the cutoff are targets too.
        batch: Windows per step.
        steps: Optimizer steps per member.
        lr: Adam learning rate.
        grad_clip: Gradient-norm clip.
        w_fail: Loss weight of the fail target.
        w_depth: Loss weight of the depth target.
        w_defect: Loss weight of the defect target.
        intervention_frac: Share of windows centred on a logged intervention.
        val_every: Steps between validation checks (best checkpoint kept).
        val_windows: Fixed validation windows per validation episode.
        members: Ensemble size.
        seed: Base seed (member i uses seed + i).
        min_filter_h: In-run training: fewest filtering hours before a
            cutoff; the window is cut at hour 0 and the state starts there from zero,
            as at prediction. ``None``: a full ``window_h`` (the pool fit).
        min_rollout_h: In-run training: fewest rollout hours after a cutoff; the
            rollout is cut at the end of the released data. ``None``: a full
            ``rollout_h``.
    """

    hidden: int = 16
    head_hidden: int = 16
    window_h: int = 240
    rollout_h: int = 144
    lookback_h: int = 168
    batch: int = 8
    steps: int = 1500
    lr: float = 3e-3
    grad_clip: float = 1.0
    w_fail: float = 1.0
    w_depth: float = 1.0
    w_defect: float = 0.5
    intervention_frac: float = 0.5
    val_every: int = 100
    val_windows: int = 4
    members: int = 5
    seed: int = 0
    min_filter_h: int | None = None
    min_rollout_h: int | None = None


def build_net(sizes: dict[str, int], n_products: int, n_suppliers: int, cfg: WM2Config):
    """The torch module (built lazily so importing this file needs no torch)."""
    import torch
    from torch import nn

    kinds = tuple(sizes)
    has_litho = "litho" in kinds
    targets = head_targets(has_litho)

    class WM2Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.kinds = kinds
            self.has_litho = has_litho
            self.cells = nn.ModuleDict(
                {k: nn.GRUCell(sizes[k], cfg.hidden) for k in kinds}
            )
            self.heads = nn.ModuleDict(
                {
                    k: nn.Sequential(
                        nn.Linear(cfg.hidden + 1, cfg.head_hidden),
                        nn.Tanh(),
                        nn.Linear(cfg.head_hidden, len(targets)),
                    )
                    for k in kinds
                }
            )
            self.product = nn.Embedding(n_products, len(targets))
            self.supplier = nn.Embedding(n_suppliers, len(targets))
            self.bias = nn.Parameter(torch.zeros(len(targets)))
            self.log_sd_depth = nn.Parameter(torch.zeros(()))
            if has_litho:
                self.log_sd_cd = nn.Parameter(torch.zeros(()))
            nn.init.zeros_(self.product.weight)
            nn.init.zeros_(self.supplier.weight)

        def run(self, inputs: dict, h0: dict | None = None, valid=None) -> dict:
            """States after each step: type -> steps x batch x nodes x hidden.

            ``valid`` (steps x batch, bool) marks real hours; on padded hours the
            state stays as it was, so a left-padded window is exactly a window that
            starts later from a zero state.
            """
            out = {}
            for kind in self.kinds:
                x = inputs[kind]
                steps, batch, nodes, width = x.shape
                h = (
                    h0[kind].reshape(batch * nodes, cfg.hidden)
                    if h0 is not None
                    else torch.zeros(batch * nodes, cfg.hidden)
                )
                states = []
                for t in range(steps):
                    new = self.cells[kind](x[t].reshape(batch * nodes, width), h)
                    if valid is not None:
                        keep = valid[t].repeat_interleave(nodes)[:, None]
                        new = torch.where(keep, new, h)
                    h = new
                    states.append(h.reshape(batch, nodes, cfg.hidden))
                out[kind] = torch.stack(states)
            return out

        def logits(
            self,
            h_dep,
            age_dep,
            h_etch,
            age_etch,
            product,
            supplier,
            h_litho=None,
            age_litho=None,
        ):
            """All lot head logits (fail, depth, defect[, cd])."""
            z = (
                self.heads["dep"](torch.cat([h_dep, age_dep[:, None]], 1))
                + self.heads["etch"](torch.cat([h_etch, age_etch[:, None]], 1))
                + self.product(product)
                + self.supplier(supplier)
                + self.bias
            )
            if self.has_litho and h_litho is not None and age_litho is not None:
                z = z + self.heads["litho"](torch.cat([h_litho, age_litho[:, None]], 1))
            return z

        def head(
            self,
            h_dep,
            age_dep,
            h_etch,
            age_etch,
            product,
            supplier,
            h_litho=None,
            age_litho=None,
        ):
            """Lot logits: fail, scaled depth mean, log defect rate (each lots)."""
            z = self.logits(
                h_dep, age_dep, h_etch, age_etch, product, supplier, h_litho, age_litho
            )
            return z[:, 0], z[:, 1], z[:, 2]

    return WM2Net()


# ------------------------------------------------------------------ samples
def intervention_hours(tensors: EpisodeTensors) -> np.ndarray:
    """Hours with a logged hold, reroute or repair on any modelled entity."""
    hits = np.zeros(tensors.n_hours, bool)
    for kind in active_model_types(tensors):
        acts = tensors.drivers[kind][:, :, list(INTERVENTION_CHANNELS)]
        hits |= acts.any(axis=(1, 2))
    return np.flatnonzero(hits)


def cutoff_bounds(n_hours: int, cfg: WM2Config) -> tuple[int, int]:
    """Allowed cutoffs ``lo <= cutoff < hi`` for an episode of ``n_hours`` hours."""
    lo = cfg.window_h if cfg.min_filter_h is None else cfg.min_filter_h
    tail = cfg.rollout_h if cfg.min_rollout_h is None else cfg.min_rollout_h
    return int(lo), int(n_hours - tail)


def draw_cutoff(
    tensors: EpisodeTensors, cfg: WM2Config, rng: np.random.Generator
) -> int:
    """A cutoff with a filter window before it and a rollout after it.

    Both are full length unless ``cfg.min_filter_h`` / ``cfg.min_rollout_h`` allow
    shorter ones (in-run training). With probability ``intervention_frac`` the rollout
    contains a logged intervention.

    Raises:
        ValueError: If the episode is too short for one window.
    """
    lo, hi = cutoff_bounds(tensors.n_hours, cfg)
    if hi <= lo:
        raise ValueError(f"episode of {tensors.n_hours} h is too short for a window")
    hours = intervention_hours(tensors)
    hours = hours[(hours >= lo) & (hours < hi + cfg.rollout_h)]
    if len(hours) and rng.random() < cfg.intervention_frac:
        hour = int(rng.choice(hours))
        return int(np.clip(hour - rng.integers(0, cfg.rollout_h), lo, hi - 1))
    return int(rng.integers(lo, hi))


def make_sample(tensors: EpisodeTensors, cutoff: int, cfg: WM2Config) -> dict[str, Any]:
    """One training window: inputs, and the lot targets unknown at the cutoff.

    A window reaching before hour 0 or past the episode's end (in-run training) is
    padded with zeros to the full ``window_h + rollout_h`` steps. Left padding is
    marked invalid, so the state starts from zero at hour 0; lots after the end are
    not targets.

    Returns:
        ``inputs`` (type -> steps x nodes x width), ``valid`` (steps, bool), and per
        target lot arrays: ``dep_node``, ``etch_node``, ``dep_index`` and
        ``etch_index`` (step of the state used, within the window), ``dep_age`` and
        ``etch_age`` (scaled), ``product``, ``supplier``, each head target's value and
        ``<target>_mask``.
    """
    start, end = cutoff - cfg.window_h, cutoff + cfg.rollout_h
    lo, hi = max(start, 0), min(end, tensors.n_hours)
    inputs = window_inputs(tensors, lo, cutoff, hi)
    if lo > start or hi < end:
        pad = ((lo - start, end - hi), (0, 0), (0, 0))
        inputs = {k: np.pad(v, pad) for k, v in inputs.items()}
    lots = tensors.lots
    lots = lots[
        (lots["etch_hour"] >= cutoff - cfg.lookback_h) & (lots["etch_hour"] < hi)
    ]
    kinds = active_model_types(tensors)
    has_litho = "litho" in kinds
    sample: dict[str, Any] = {"inputs": inputs, "valid": np.arange(start, end) >= lo}
    for role in kinds:
        hour = lots[f"{role}_hour"].to_numpy(int)
        sample[f"{role}_node"] = lots[f"{role}_node"].to_numpy(int)
        sample[f"{role}_index"] = np.where(hour >= cutoff, hour, cutoff - 1) - start
        sample[f"{role}_age"] = np.maximum(cutoff - hour, 0) / AGE_SCALE_H
    sample["product"] = lots["product_idx"].to_numpy(int)
    sample["supplier"] = lots["supplier_idx"].to_numpy(int)
    for target in head_targets(has_litho):
        value = lots[target].to_numpy(float)
        known = lots[f"{target}_known_h"].to_numpy(float)
        mask = np.isfinite(value) & np.isfinite(known) & (known > cutoff)
        sample[target] = np.where(mask, value, 0.0)
        sample[f"{target}_mask"] = mask
    return sample


def _collate(samples: list[dict[str, Any]]):
    import torch

    kinds = tuple(samples[0]["inputs"])
    inputs = {
        k: torch.tensor(np.stack([s["inputs"][k] for s in samples], axis=1))
        for k in kinds
    }
    valid = np.stack([s["valid"] for s in samples], axis=1)
    valid = None if valid.all() else torch.tensor(valid)
    lots = {}
    keys = [k for k in samples[0] if k not in ("inputs", "valid")]
    for key in keys:
        lots[key] = np.concatenate([s[key] for s in samples])
    lots["batch"] = np.concatenate(
        [np.full(len(s["product"]), i) for i, s in enumerate(samples)]
    )
    return inputs, lots, valid


def sample_loss(
    net,
    samples: list[dict[str, Any]],
    cfg: WM2Config,
    depth_scale,
    cd_scale: tuple[float, float] | None = None,
):
    """Masked negative log-likelihood of a batch of windows (mean per target)."""
    import torch
    import torch.nn.functional as fn

    inputs, lots, valid = _collate(samples)
    states = net.run(inputs, valid=valid)
    batch = torch.tensor(lots["batch"])

    def pick(role):
        index = torch.tensor(lots[f"{role}_index"])
        node = torch.tensor(lots[f"{role}_node"])
        return states[role][index, batch, node]

    h_litho = pick("litho") if "litho" in states else None
    age_litho = (
        torch.tensor(lots["litho_age"], dtype=torch.float32)
        if "litho" in states
        else None
    )
    z = net.logits(
        pick("dep"),
        torch.tensor(lots["dep_age"], dtype=torch.float32),
        pick("etch"),
        torch.tensor(lots["etch_age"], dtype=torch.float32),
        torch.tensor(lots["product"]),
        torch.tensor(lots["supplier"]),
        h_litho=h_litho,
        age_litho=age_litho,
    )
    fail_z, depth_z, defect_z = z[:, 0], z[:, 1], z[:, 2]
    total = torch.zeros(())
    parts = {}
    m = torch.tensor(lots["fail_mask"])
    if m.any():
        y = torch.tensor(lots["fail"], dtype=torch.float32)
        nll = fn.binary_cross_entropy_with_logits(fail_z[m], y[m], reduction="mean")
        parts["fail"] = nll * WAFERS_PER_LOT
        total = total + cfg.w_fail * parts["fail"]
    m = torch.tensor(lots["depth_dev_mask"])
    if m.any():
        centre, spread = depth_scale
        y = (torch.tensor(lots["depth_dev"], dtype=torch.float32) - centre) / spread
        sd = torch.exp(net.log_sd_depth)
        nll = 0.5 * ((y[m] - depth_z[m]) / sd) ** 2 + net.log_sd_depth
        parts["depth"] = nll.mean()
        total = total + cfg.w_depth * parts["depth"]
    if (
        "litho" in states
        and cd_scale is not None
        and np.all(np.isfinite(cd_scale))
        and "cd_dev_mask" in lots
    ):
        m = torch.tensor(lots["cd_dev_mask"])
        if m.any():
            c_cd, s_cd = cd_scale
            y = (torch.tensor(lots["cd_dev"], dtype=torch.float32) - c_cd) / s_cd
            sd_cd = torch.exp(net.log_sd_cd)
            nll = 0.5 * ((y[m] - z[:, 3][m]) / sd_cd) ** 2 + net.log_sd_cd
            parts["cd"] = nll.mean()
            total = total + cfg.w_depth * parts["cd"]
    m = torch.tensor(lots["defect_count_mask"])
    if m.any():
        y = torch.tensor(lots["defect_count"], dtype=torch.float32)
        parts["defect"] = fn.poisson_nll_loss(defect_z[m], y[m], log_input=True)
        total = total + cfg.w_defect * parts["defect"]
    return total, {k: float(v.detach()) for k, v in parts.items()}


# ----------------------------------------------------------------- training
def train_member(
    train: list[EpisodeTensors],
    validation: list[EpisodeTensors],
    cfg: WM2Config,
    member: int,
    depth_scale: tuple[float, float],
    progress: Callable[[dict[str, Any]], None] | None = None,
    *,
    init: dict[str, Any] | None = None,
    keep_optimizer: bool = False,
    cd_scale: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Train one ensemble member; keep the checkpoint with the best validation loss.

    Args:
        train: Training episodes' inputs.
        validation: Validation episodes' inputs.
        cfg: Model and training settings.
        member: Ensemble index (seeds the member).
        depth_scale: Centre and spread of lot depth deviation (scaler units).
        progress: Called after every validation with ``member``, ``step``, ``train``
            and ``val`` (the job's heartbeat).
        init: Warm start (in-run refits): ``state_dict`` and optionally
            ``optimizer`` from an earlier fit, shaped for these episodes.
        keep_optimizer: Also return the optimizer state, for the next warm start.

    Returns:
        ``state_dict``, ``config``, ``sizes``, ``n_products``, ``n_suppliers``,
        ``history`` (step, train and validation loss), ``best_step``,
        ``depth_scale``, ``skipped`` (steps whose batch had no known target) and,
        with ``keep_optimizer``, ``optimizer``. Without validation episodes the
        final weights are returned.

    Raises:
        ValueError: If there are no training episodes.
    """
    import torch

    if not train:
        raise ValueError("train_member needs training episodes")
    seed = cfg.seed + member
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sizes = input_sizes(train[0])
    n_products, n_suppliers = len(train[0].products), len(train[0].suppliers)
    net = build_net(sizes, n_products, n_suppliers, cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    if init is not None:
        net.load_state_dict(init["state_dict"])
        if init.get("optimizer") is not None:
            opt.load_state_dict(init["optimizer"])
    val_rng = np.random.default_rng(10_000 + cfg.seed)
    val_samples = [
        make_sample(t, draw_cutoff(t, cfg, val_rng), cfg)
        for t in validation
        for _ in range(cfg.val_windows)
    ]
    best, best_step, history, skipped = None, -1, [], 0
    for step in range(cfg.steps):
        picks = rng.integers(0, len(train), cfg.batch)
        samples = [
            make_sample(train[i], draw_cutoff(train[i], cfg, rng), cfg) for i in picks
        ]
        loss, _ = sample_loss(net, samples, cfg, depth_scale, cd_scale=cd_scale)
        if loss.requires_grad:  # early in a run a batch can hold no known target
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            opt.step()
        else:
            skipped += 1
        if val_samples and (step % cfg.val_every == 0 or step == cfg.steps - 1):
            with torch.no_grad():
                val = np.mean(
                    [
                        float(
                            sample_loss(
                                net,
                                val_samples[i : i + cfg.batch],
                                cfg,
                                depth_scale,
                                cd_scale=cd_scale,
                            )[0]
                        )  # fmt: skip
                        for i in range(0, len(val_samples), cfg.batch)
                    ]
                )
            history.append(
                {"step": step, "train": float(loss.detach()), "val": float(val)}
            )
            logger.info(
                "member %d step %d train %.4f val %.4f", member, step, loss, val
            )
            if progress is not None:
                progress({"member": member, **history[-1]})
            if best is None or val < min(
                h["val"] for h in history[:-1] or [history[-1]]
            ):
                best = {k: v.detach().clone() for k, v in net.state_dict().items()}
                best_step = step
    if best is None:
        best = {k: v.detach().clone() for k, v in net.state_dict().items()}
    out = {
        "state_dict": best,
        "config": asdict(cfg),
        "sizes": sizes,
        "n_products": n_products,
        "n_suppliers": n_suppliers,
        "history": history,
        "best_step": best_step,
        "depth_scale": depth_scale,
        "skipped": skipped,
    }
    if cd_scale is not None:
        out["cd_scale"] = cd_scale
    if keep_optimizer:
        out["optimizer"] = copy.deepcopy(opt.state_dict())
    return out


def load_member(trained: dict[str, Any]):
    """The torch module of a trained member, in eval mode."""
    cfg = WM2Config(**trained["config"])
    net = build_net(
        trained["sizes"], trained["n_products"], trained["n_suppliers"], cfg
    )
    net.load_state_dict(trained["state_dict"])
    net.eval()
    return net
