"""Checker: commit, then reveal (POPPER-style sequential falsification, Huang et al.).

A hypothesis (a column of a view moved in a direction on one entity since a time) is
registered at time t. Each later window of ``window_h`` hours (its view's
``view_window_h`` if set), of lots released after the previous window, is
tested once with :func:`compare`, so evidence is never reused.
Its oriented z is calibrated against an in-run null: the same comparison on every
entity of that type over the run's past windows before the claim, joined at each
checked window by the type's other entities in that window, never the claimed one (p =
(1 + #null >= z) / (1 + n)). Vovk's calibrator e = kappa p^(kappa - 1), capped per
window at sqrt(1/alpha), turns p into an e-value; e-values multiply, and the claim is
accepted at E >= 1/alpha (Ville's inequality bounds a false accept by alpha). P(real) =
E / (1 + E). A claim expires ``expire_h`` after its null is big enough for that many
windows beating it to reach 1/alpha (early nulls are small), and
``max_open_h`` after registration at the latest.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ai_semi.methods.helpers import compare
from ai_semi.released import ReleasedTables

# A function that adds a claim's derived column to a view (agents' scripts).
LIVE = ("open", "accepted")  # still tested or leading: shown to agents, reviewable
TOLERANCE_H = 1e-6  # windows step by window_h; their float sums fall short by ~1e-14 h
Derive = Callable[["Hypothesis", pd.DataFrame], pd.DataFrame]


@dataclass(frozen=True)
class Hypothesis:
    """What is claimed: ``column`` of ``view`` moved by ``direction`` on an entity.

    Attributes:
        view: A :meth:`ReleasedTables.view` name (sensor, depth, defect, film, ...).
        column: The value column (or the name a script's derived column gets).
        entity_type: One of the request entity types.
        entity_col: The view's column naming the entity.
        entity_id: The entity.
        direction: +1 (up) or -1 (down).
        since_h: The change started here; the earlier level ends here, h.
        by: Who claims it (``fixed_script`` or an agent role).
        script: Code deriving ``column`` (agents), else "".
        state: A model claim's ``fit(tables)`` result, made at claim time (base64
            pickle, opened only in the sandbox), else "".
        fitted_h: For a past model reused as is, the hour of its fit call (its
            training data ends there), from the system's record; else None.
        model: What the state holds, as the jail read it: a learned
            model's class, "statistic", or "" (no state, or an older claim).
        fit_on: Where the state was fitted for this claim: "gpu", "vm", or "" (none
            ran: a past model reused as is, or an older claim).
    """

    view: str
    column: str
    entity_type: str
    entity_col: str
    entity_id: str
    direction: int
    since_h: float
    by: str = ""
    script: str = ""
    state: str = ""
    fitted_h: float | None = None
    model: str = ""
    fit_on: str = ""

    @staticmethod
    def fitted(run: dict[str, Any], state: str = "") -> dict[str, str]:
        """``state`` (the run's new fit, else ``state``), ``model`` and ``fit_on``
        from a claim's code run in the jail."""
        model = run.get("model") or {}
        name = model.get("class") or ("statistic" if model.get("kind") else "")
        where = "gpu" if run.get("gpu") else "vm" if run.get("state") else ""
        return {"state": run.get("state") or state, "model": name, "fit_on": where}


@dataclass
class Claim:
    """A registered hypothesis and its running evidence."""

    claim_id: int
    hyp: Hypothesis
    registered_h: float
    last_h: float
    null: np.ndarray
    e_value: float = 1.0
    status: str = "open"  # open | accepted | rejected | closed
    decided_h: float = math.nan
    windows: list[dict[str, Any]] = field(default_factory=list)
    clock_h: float = math.nan  # expiry clock start: once the null can support a pass

    @property
    def p_real(self) -> float:
        """E / (1 + E): posterior with prior odds 1, reading E as a Bayes factor."""
        return self.e_value / (1.0 + self.e_value)


def model_of(hyp: Hypothesis) -> dict[str, Any]:
    """A model claim's kind for its event: learned (with its class) or
    statistic, and whether its fit ran on the GPU (None: no fit ran for it)."""
    learned = hyp.model not in ("", "statistic")
    kind = "learned" if learned else hyp.model or "unknown"
    gpu = {"gpu": True, "vm": False}.get(hyp.fit_on)
    return {"kind": kind, "class": hyp.model if learned else None, "gpu": gpu}


def _log_claim(claim: Claim, log, **extra: Any) -> None:
    """One ``claim`` event (the explorer's Claims lane)."""
    hyp = claim.hyp
    way = "up" if hyp.direction > 0 else "down"
    words = f"{hyp.column} {way} on {hyp.entity_id} since {hyp.since_h:.0f} h"
    log(
        "claim",
        claim_id=claim.claim_id,
        role=hyp.by,
        tool="script" if hyp.script else "compare",
        entity_id=hyp.entity_id,
        words=words,
        streams=[hyp.view],
        null_n=len(claim.null),
        **({"model": model_of(hyp)} if hyp.state else {}),  # no false-accept bound
        **extra,
    )


class Checker:
    """Registers hypotheses and tests each on fresh windows.

    Args:
        cfg: ``methods.toml [checker]``.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.claims: dict[int, Claim] = {}

    def frame(self, hyp: Hypothesis, tables: ReleasedTables, derive: Derive | None):
        """The view a hypothesis reads, with its derived column if scripted."""
        view = tables.view(hyp.view)
        return derive(hyp, view) if hyp.script and derive and not view.empty else view

    def find(self, hyp: Hypothesis) -> Claim | None:
        """An open or accepted claim on the same view, column, entity, direction."""
        key = (hyp.view, hyp.column, hyp.entity_id, hyp.direction)
        for c in self.claims.values():
            h = c.hyp
            same = key == (h.view, h.column, h.entity_id, h.direction)
            if same and c.status in LIVE:
                return c
        return None

    def register(
        self,
        hyp: Hypothesis,
        tables: ReleasedTables,
        now_h: float,
        log,
        derive: Derive | None = None,
        **extra: Any,
    ) -> Claim | None:
        """Commit a hypothesis now and build its null; None if already registered."""
        if self.find(hyp) is not None:
            return None
        cfg, nulls, win = self.cfg, [], self.window_h(hyp)
        # A model's null: only windows that start after its fit (earlier ones are
        # in-sample); a refit has none yet, a model reused as is those since its fit
        back = int(cfg["lookback_h"] // win)
        if hyp.state:
            fitted = hyp.fitted_h
            after = 0.0 if fitted is None else (hyp.since_h - fitted) / win
            back = min(back, max(0, math.floor(after + TOLERANCE_H)))
        frame = self.frame(hyp, tables, derive) if back else None
        for k in range(1, back + 1):
            end = hyp.since_h - (k - 1) * win
            past = compare(
                frame,
                hyp.entity_col,
                hyp.column,
                end - win,
                end,
                None,
                cfg["baseline_h"],
                cfg["min_n"],
            )
            nulls.append(hyp.direction * past["z"].to_numpy(float))
        null = np.concatenate(nulls) if nulls else np.array([])
        claim = Claim(len(self.claims) + 1, hyp, now_h, now_h, null[np.isfinite(null)])
        self.claims[claim.claim_id] = claim
        _log_claim(claim, log, **extra)
        return claim

    def relog(self, log) -> None:
        """Log the live claims again (a continued run's own file then names them),
        with the window each is now checked on (its null keeps its own)."""
        for c in self.claims.values():
            if c.status in LIVE:
                _log_claim(c, log, carried=True, window_h=self.window_h(c.hyp))

    def evaluate(
        self,
        tables: ReleasedTables,
        now_h: float,
        alpha: float,
        log,
        derive: Derive | None = None,
    ) -> list[Claim]:
        """Test every open claim on each complete new window; return new accepts."""
        cfg, accepted = self.cfg, []
        cap, bar = math.sqrt(1.0 / alpha), (1.0 / alpha) * (1 - 1e-9)
        for c in [c for c in self.claims.values() if c.status == "open"]:
            frame, win = None, self.window_h(c.hyp)
            while c.status == "open" and now_h - c.last_h >= win:
                frame = self.frame(c.hyp, tables, derive) if frame is None else frame
                start, end = c.last_h, c.last_h + win
                h = c.hyp
                result = compare(
                    frame,
                    h.entity_col,
                    h.column,
                    start,
                    end,
                    h.since_h,
                    cfg["baseline_h"],
                    cfg["min_n"],
                )
                zs = h.direction * result["z"].astype(float)
                z = float(zs.get(h.entity_id, math.nan))
                others = zs.drop(h.entity_id, errors="ignore").to_numpy(float)
                c.null = np.concatenate([c.null, others[np.isfinite(others)]])
                if math.isnan(c.clock_h) and self._can_pass(len(c.null), cap, bar, win):
                    c.clock_h = start
                e = 1.0
                if math.isfinite(z):
                    p = (1 + int((c.null >= z).sum())) / (1 + len(c.null))
                    e = min(cfg["kappa"] * p ** (cfg["kappa"] - 1), cap)
                c.e_value *= e
                c.last_h = end
                if c.e_value >= bar:
                    c.status, c.decided_h = "accepted", now_h
                    accepted.append(c)
                elif end >= self.expires_h(c) - TOLERANCE_H:
                    c.status, c.decided_h = "rejected", now_h
                decision = {"open": "open", "accepted": "accept", "rejected": "reject"}[
                    c.status
                ]
                window = {
                    "window_start_h": start,
                    "window_end_h": end,
                    "z": z if math.isfinite(z) else None,
                    "n": int(result["n"].get(h.entity_id, 0)),  # 0: under min_n rows
                    "null_n": len(c.null),
                }
                c.windows.append(window | {"e": e})
                log(
                    "check",
                    claim_id=c.claim_id,
                    e=e,  # this window's (kept with the value run behind it)
                    e_value=c.e_value,
                    threshold=1.0 / alpha,
                    decision=decision,
                    **window,
                )
        return accepted

    def window_h(self, hyp: Hypothesis) -> float:
        """A claim's window, h: its view's ``view_window_h``, else ``window_h``."""
        views = self.cfg.get("view_window_h") or {}
        return float(views.get(hyp.view, self.cfg["window_h"]))

    def _can_pass(self, null_n: int, cap: float, bar: float, win: float) -> bool:
        """Whether ``expire_h`` of ``win`` h windows beating ``null_n`` nulls reach
        the bar."""
        kappa, windows = self.cfg["kappa"], self.cfg["expire_h"] / win
        return min(kappa * (1 + null_n) ** (1 - kappa), cap) ** windows >= bar

    def expires_h(self, claim: Claim) -> float:
        """When an open claim is rejected, h: ``expire_h`` after its expiry clock
        starts, and ``max_open_h`` after registration at the latest."""
        latest = claim.registered_h + self.cfg["max_open_h"]
        if math.isnan(claim.clock_h):
            return latest
        return min(claim.clock_h + self.cfg["expire_h"], latest)

    def close(self, entity_id: str, now_h: float) -> list[Claim]:
        """End open and accepted claims on an entity (after a verdict or repair)."""
        ended = [
            c
            for c in self.claims.values()
            if c.hyp.entity_id == entity_id and c.status in ("open", "accepted")
        ]
        for c in ended:
            c.status, c.decided_h = "closed", now_h
        return ended

    def accepted(self, now_h: float, ttl_h: float) -> list[Claim]:
        """Accepted claims decided within ``ttl_h``, best first."""
        live = [
            c
            for c in self.claims.values()
            if c.status == "accepted" and now_h - c.decided_h < ttl_h
        ]
        return sorted(live, key=lambda c: -c.e_value)
