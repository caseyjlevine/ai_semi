"""WM2 part B: where the wafers go under an action, with wafer conservation.

An hourly fluid model of the line: starts -> deposition tools -> etch chambers. Every
quantity is estimated at the decision time from that episode's released data, never
from entity identities:

- start rate and the deposition tools' shares of starts (recent lot history);
- routing fractions deposition tool -> chamber (recent lot history);
- capacities (a high percentile of each tool's hourly throughput);
- work in progress: lots started but not deposited (spread by start shares), and lots
  deposited but not etched (their deposition tool is known; spread by its routing).

The rules are the fab's dispatch rules: a hold or downtime stops a tool and its queue
waits; a reroute stops it, moves its queue to the other tools, and sends new arrivals
elsewhere, in proportion to the remaining routing fractions. Wafers are conserved:
every cohort wafer is either still queued or has been processed exactly once.

Only the cohort is followed: wafers in progress at the decision time and starts within
``cohort_h``. Later starts queue behind them (first in, first out), so they do not
change when cohort wafers are processed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wm2.wm2_data import LineEpisode

CAPACITY_PERCENTILE = 90
RATE_WINDOW_H = 168.0


@dataclass
class FlowState:
    """The line at a decision time (wafers and wafers per hour).

    Attributes:
        start_wph: Cohort starts per hour.
        dep_share: Share of starts per deposition tool (sums to 1).
        route: Deposition tool x chamber routing fractions (rows sum to 1).
        dep_cap: Wafers per hour per deposition tool when running.
        etch_cap: Wafers per hour per chamber when running.
        dep_queue: Cohort wafers waiting at or in each deposition tool.
        etch_queue: Deposition tool x chamber: cohort wafers waiting at a chamber,
            by the tool they came from.
    """

    start_wph: float
    dep_share: np.ndarray
    route: np.ndarray
    dep_cap: np.ndarray
    etch_cap: np.ndarray
    dep_queue: np.ndarray
    etch_queue: np.ndarray
    litho_share: np.ndarray | None = None
    litho_cap: np.ndarray | None = None
    litho_queue: np.ndarray | None = None

    @property
    def wafers(self) -> float:
        """Cohort wafers in the line now."""
        extra = float(self.litho_queue.sum()) if self.litho_queue is not None else 0.0
        return float(self.dep_queue.sum() + extra + self.etch_queue.sum())


@dataclass
class FlowPlan:
    """What the action does to each tool, per future hour.

    Attributes:
        dep_down: Hours x deposition tools, True where the tool does not process.
        etch_down: Hours x chambers, likewise.
        dep_reroute: Hours x deposition tools, True where its work is sent elsewhere.
        etch_reroute: Hours x chambers, likewise.
        litho_down: Optional hours x scanners, True where the scanner is down.
        litho_reroute: Optional hours x scanners, True where work routes elsewhere.
    """

    dep_down: np.ndarray
    etch_down: np.ndarray
    dep_reroute: np.ndarray
    etch_reroute: np.ndarray
    litho_down: np.ndarray | None = None
    litho_reroute: np.ndarray | None = None

    @classmethod
    def idle(cls, hours: int, n_dep: int, n_etch: int, n_litho: int = 0) -> FlowPlan:
        """No action: everything runs."""
        return cls(
            np.zeros((hours, n_dep), bool),
            np.zeros((hours, n_etch), bool),
            np.zeros((hours, n_dep), bool),
            np.zeros((hours, n_etch), bool),
            np.zeros((hours, n_litho), bool) if n_litho else None,
            np.zeros((hours, n_litho), bool) if n_litho else None,
        )


@dataclass
class FlowResult:
    """Wafers processed per hour (cohort only).

    Attributes:
        etched: Hours x deposition tool x chamber: wafers etched on chamber c that
            were deposited on tool d.
        deposited: Hours x deposition tools.
        left: Cohort wafers still queued when the run stopped.
        exposed: Optional hours x scanners (when litho is modelled).
        etched_by_litho: Optional hours x dep x litho x etch (when litho is modelled).
    """

    etched: np.ndarray
    deposited: np.ndarray
    left: float
    exposed: np.ndarray | None = None
    etched_by_litho: np.ndarray | None = None


def estimate_flow(
    line: LineEpisode, as_of_h: float, window_h: float = RATE_WINDOW_H
) -> FlowState:
    """The flow state at ``as_of_h`` from data released by then.

    Raises:
        ValueError: If nothing was etched in the window (no rates to estimate).
    """
    snap = line.snapshot(as_of_h)
    lots = snap.lots
    n_dep, n_etch = line.n_nodes("dep"), line.n_nodes("etch")
    n_litho = line.n_nodes("litho") if "litho" in line.features else 0
    lot_size = float(line.refs.wafers_per_lot)
    since = as_of_h - window_h
    done = lots[(lots["etch_node"] >= 0) & (lots["etch_out_h"] > since)]
    if done.empty:
        raise ValueError(f"no lots etched in the {window_h} h before {as_of_h} h")
    flows = np.zeros((n_dep, n_etch))
    np.add.at(
        flows, (done["dep_node"].to_numpy(int), done["etch_node"].to_numpy(int)), 1
    )
    # A tool with no recent lots routes like the fleet.
    fleet = flows.sum(axis=0) / flows.sum()
    route = np.where(
        flows.sum(axis=1, keepdims=True) > 0,
        flows / np.maximum(flows.sum(axis=1, keepdims=True), 1),
        fleet,
    )
    deposited = lots[(lots["dep_node"] >= 0) & (lots["dep_out_h"] > since)]
    dep_counts = np.bincount(deposited["dep_node"].to_numpy(int), minlength=n_dep)
    dep_share = dep_counts / max(dep_counts.sum(), 1)
    started = lots[lots["start_h"] > since]
    start_wph = len(started) * lot_size / window_h
    kinds = ("dep", "litho", "etch") if n_litho else ("dep", "etch")
    caps = {}
    for kind in kinds:
        processed = snap.x[kind][:, :, line.features[kind].index("processed")]
        lo = max(0, int(since))
        recent = processed[lo : int(np.floor(as_of_h))]
        caps[kind] = np.array(
            [
                np.percentile(col[col > 0], CAPACITY_PERCENTILE)
                if (col > 0).any()
                else 0
                for col in np.nan_to_num(recent).T
            ]
        )
    waiting_dep = lots[(lots["dep_node"] < 0)]
    dep_queue = len(waiting_dep) * lot_size * dep_share
    if not n_litho:
        waiting_etch = lots[(lots["dep_node"] >= 0) & (lots["etch_node"] < 0)]
        by_dep = np.bincount(waiting_etch["dep_node"].to_numpy(int), minlength=n_dep)
        etch_queue = by_dep[:, None] * lot_size * route
        return FlowState(
            start_wph,
            dep_share,
            route,
            caps["dep"],
            caps["etch"],
            dep_queue,
            etch_queue,
        )
    exposed = lots[(lots["litho_node"] >= 0) & (lots["litho_out_h"] > since)]
    litho_counts = np.bincount(exposed["litho_node"].to_numpy(int), minlength=n_litho)
    litho_share = (
        litho_counts / litho_counts.sum()
        if litho_counts.sum() > 0
        else np.full(n_litho, 1.0 / n_litho)
    )
    waiting_litho = lots[(lots["dep_node"] >= 0) & (lots["litho_node"] < 0)]
    by_dep_l = np.bincount(waiting_litho["dep_node"].to_numpy(int), minlength=n_dep)
    litho_queue = by_dep_l[:, None] * lot_size * litho_share[None, :]
    waiting_etch = lots[
        (lots["dep_node"] >= 0) & (lots["litho_node"] >= 0) & (lots["etch_node"] < 0)
    ]
    by_dl = np.zeros((n_dep, n_litho))
    np.add.at(
        by_dl,
        (
            waiting_etch["dep_node"].to_numpy(int),
            waiting_etch["litho_node"].to_numpy(int),
        ),
        lot_size,
    )
    etch_queue_3d = by_dl[:, :, None] * route[:, None, :]
    return FlowState(
        start_wph,
        dep_share,
        route,
        caps["dep"],
        caps["etch"],
        dep_queue,
        etch_queue_3d,
        litho_share=litho_share,
        litho_cap=caps["litho"],
        litho_queue=litho_queue,
    )


def _renormalize(weights: np.ndarray, excluded: np.ndarray) -> np.ndarray:
    """Weights over the tools not excluded (rows sum to 1); unchanged if all are."""
    kept = np.where(excluded, 0.0, weights)
    total = kept.sum(axis=-1, keepdims=True)
    return np.where(total > 0, kept / np.where(total > 0, total, 1), weights)


def simulate(
    state: FlowState, plan: FlowPlan, cohort_h: int, max_drain_h: int
) -> FlowResult:
    """Run the cohort through the line hour by hour until it is etched.

    Args:
        state: From :func:`estimate_flow`.
        plan: The action's effect per hour; hours past its end run normally.
        cohort_h: Starts during the first ``cohort_h`` hours join the cohort.
        max_drain_h: Hours after ``cohort_h`` before stopping anyway.

    Returns:
        Wafers deposited and etched per hour, and wafers left over.
    """
    if state.litho_share is not None and state.litho_cap is not None:
        return _simulate_with_litho(state, plan, cohort_h, max_drain_h)
    n_dep, n_etch = state.route.shape
    dep_q = state.dep_queue.astype(float).copy()
    etch_q = state.etch_queue.astype(float).copy()
    etched, deposited = [], []
    total_h = cohort_h + max_drain_h
    was_rerouted_dep = np.zeros(n_dep, bool)
    was_rerouted_etch = np.zeros(n_etch, bool)
    idle_dep, idle_etch = np.zeros(n_dep, bool), np.zeros(n_etch, bool)
    for h in range(total_h):
        if h < len(plan.dep_down):
            dep_down, etch_down = plan.dep_down[h], plan.etch_down[h]
            dep_rr, etch_rr = plan.dep_reroute[h], plan.etch_reroute[h]
        else:
            dep_down, etch_down, dep_rr, etch_rr = (
                idle_dep,
                idle_etch,
                idle_dep,
                idle_etch,
            )
        # A reroute's start moves the tool's queue to the others.
        for d in np.flatnonzero(dep_rr & ~was_rerouted_dep):
            share = _renormalize(state.dep_share, dep_rr)
            moved, dep_q[d] = dep_q[d], 0.0
            dep_q += moved * share
        for c in np.flatnonzero(etch_rr & ~was_rerouted_etch):
            moved = etch_q[:, c].copy()
            etch_q[:, c] = 0.0
            etch_q += moved[:, None] * _renormalize(state.route, etch_rr)
        was_rerouted_dep, was_rerouted_etch = dep_rr, etch_rr
        if h < cohort_h:
            dep_q += state.start_wph * _renormalize(state.dep_share, dep_rr)
        dep_out = np.minimum(dep_q, state.dep_cap * ~(dep_down | dep_rr))
        dep_q -= dep_out
        etch_q += dep_out[:, None] * _renormalize(state.route, etch_rr)
        load = etch_q.sum(axis=0)
        cap = state.etch_cap * ~(etch_down | etch_rr)
        frac = np.divide(
            np.minimum(load, cap), load, out=np.zeros(n_etch), where=load > 0
        )
        out = etch_q * frac[None, :]
        etch_q -= out
        etched.append(out)
        deposited.append(dep_out)
        if h >= cohort_h - 1 and dep_q.sum() + etch_q.sum() < 1e-6:
            break
    return FlowResult(
        np.array(etched), np.array(deposited), float(dep_q.sum() + etch_q.sum())
    )


def _simulate_with_litho(
    state: FlowState, plan: FlowPlan, cohort_h: int, max_drain_h: int
) -> FlowResult:
    """Three-stage cohort simulation: starts -> dep -> litho -> etch."""
    assert state.litho_share is not None and state.litho_cap is not None
    assert state.litho_queue is not None
    n_dep, n_etch = state.route.shape
    n_litho = len(state.litho_share)
    dep_q = state.dep_queue.astype(float).copy()
    litho_q = state.litho_queue.astype(float).copy()
    etch_q = state.etch_queue.astype(float).copy()
    etched, etched_3d, exposed, deposited = [], [], [], []
    total_h = cohort_h + max_drain_h
    was_rr_dep = np.zeros(n_dep, bool)
    was_rr_litho = np.zeros(n_litho, bool)
    was_rr_etch = np.zeros(n_etch, bool)
    idle_dep, idle_litho, idle_etch = (
        np.zeros(n_dep, bool),
        np.zeros(n_litho, bool),
        np.zeros(n_etch, bool),
    )
    for h in range(total_h):
        if h < len(plan.dep_down):
            dep_down, etch_down = plan.dep_down[h], plan.etch_down[h]
            dep_rr, etch_rr = plan.dep_reroute[h], plan.etch_reroute[h]
            litho_down = (
                plan.litho_down[h] if plan.litho_down is not None else idle_litho
            )
            litho_rr = (
                plan.litho_reroute[h] if plan.litho_reroute is not None else idle_litho
            )
        else:
            dep_down, litho_down, etch_down = idle_dep, idle_litho, idle_etch
            dep_rr, litho_rr, etch_rr = idle_dep, idle_litho, idle_etch
        for d in np.flatnonzero(dep_rr & ~was_rr_dep):
            moved, dep_q[d] = dep_q[d], 0.0
            dep_q += moved * _renormalize(state.dep_share, dep_rr)
        for s in np.flatnonzero(litho_rr & ~was_rr_litho):
            moved = litho_q[:, s].copy()
            litho_q[:, s] = 0.0
            litho_q += (
                moved[:, None] * _renormalize(state.litho_share, litho_rr)[None, :]
            )
        for c in np.flatnonzero(etch_rr & ~was_rr_etch):
            moved = etch_q[:, :, c].copy()
            etch_q[:, :, c] = 0.0
            etch_q += moved[:, :, None] * _renormalize(state.route, etch_rr)[:, None, :]
        was_rr_dep, was_rr_litho, was_rr_etch = dep_rr, litho_rr, etch_rr
        if h < cohort_h:
            dep_q += state.start_wph * _renormalize(state.dep_share, dep_rr)
        dep_out = np.minimum(dep_q, state.dep_cap * ~(dep_down | dep_rr))
        dep_q -= dep_out
        litho_q += dep_out[:, None] * _renormalize(state.litho_share, litho_rr)[None, :]
        l_load = litho_q.sum(axis=0)
        l_cap = state.litho_cap * ~(litho_down | litho_rr)
        l_frac = np.divide(
            np.minimum(l_load, l_cap), l_load, out=np.zeros(n_litho), where=l_load > 0
        )
        litho_out = litho_q * l_frac[None, :]
        litho_q -= litho_out
        etch_q += litho_out[:, :, None] * _renormalize(state.route, etch_rr)[:, None, :]
        e_load = etch_q.sum(axis=(0, 1))
        e_cap = state.etch_cap * ~(etch_down | etch_rr)
        e_frac = np.divide(
            np.minimum(e_load, e_cap), e_load, out=np.zeros(n_etch), where=e_load > 0
        )
        out_3d = etch_q * e_frac[None, None, :]
        etch_q -= out_3d
        etched_3d.append(out_3d)
        etched.append(out_3d.sum(axis=1))
        exposed.append(litho_out.sum(axis=0))
        deposited.append(dep_out)
        left = float(dep_q.sum() + litho_q.sum() + etch_q.sum())
        if h >= cohort_h - 1 and left < 1e-6:
            break
    return FlowResult(
        np.array(etched),
        np.array(deposited),
        float(dep_q.sum() + litho_q.sum() + etch_q.sum()),
        exposed=np.array(exposed),
        etched_by_litho=np.array(etched_3d),
    )


def action_plan(
    entity_type: str,
    node: int,
    kind: str,
    hours: float,
    clean_h: float,
    repair_h: float,
    n_dep: int,
    n_etch: int,
    n_litho: int = 0,
) -> tuple[FlowPlan, dict[str, np.ndarray]]:
    """The flow plan and the health drivers' action channels for one action.

    Args:
        entity_type: ``dep``, ``litho`` or ``etch``.
        node: The entity's node index within its type.
        kind: ``none``, ``hold``, ``reroute``, ``wet_clean`` or ``inspect_repair``.
        hours: Hold, reroute or inspection hours.
        clean_h: Wet-clean (or PM) duration, hours.
        repair_h: Repair duration after an inspection, hours.
        n_dep: Deposition tools.
        n_etch: Chambers.
        n_litho: Scanners (0 when litho is not tracked).

    Returns:
        The :class:`FlowPlan` and, per type, hours x nodes x 4 action channels
        (hold, reroute, clean, repair; ``wm2_data.ACTION_CHANNELS``).

    Raises:
        ValueError: On an unknown action kind or entity type.
    """
    allowed = ("dep", "litho", "etch") if n_litho else ("dep", "etch")
    if entity_type not in allowed:
        raise ValueError(f"entity type must be in {allowed}, got {entity_type!r}")
    steps = {"none": 0, "hold": hours, "reroute": hours, "wet_clean": clean_h}
    if kind == "inspect_repair":
        span = int(np.ceil(hours + repair_h))
    elif kind in steps:
        span = int(np.ceil(steps[kind]))
    else:
        raise ValueError(f"unknown action kind {kind!r}")
    span = max(span, 1)
    plan = FlowPlan.idle(span, n_dep, n_etch, n_litho)
    channels = {
        "dep": np.zeros((span, n_dep, 4), np.float32),
        "etch": np.zeros((span, n_etch, 4), np.float32),
    }
    if n_litho:
        channels["litho"] = np.zeros((span, n_litho, 4), np.float32)
    down_map = {"dep": plan.dep_down, "etch": plan.etch_down, "litho": plan.litho_down}
    rr_map = {
        "dep": plan.dep_reroute,
        "etch": plan.etch_reroute,
        "litho": plan.litho_reroute,
    }
    down, reroute, acts = (
        down_map[entity_type],
        rr_map[entity_type],
        channels[entity_type],
    )
    assert down is not None and reroute is not None
    if kind == "hold":
        down[: int(np.ceil(hours)), node] = True
        acts[: int(np.ceil(hours)), node, 0] = 1
    elif kind == "reroute":
        reroute[: int(np.ceil(hours)), node] = True
        acts[: int(np.ceil(hours)), node, 1] = 1
    elif kind == "wet_clean":
        down[: int(np.ceil(clean_h)), node] = True
        acts[: int(np.ceil(clean_h)), node, 2] = 1
    elif kind == "inspect_repair":
        inspect = int(np.ceil(hours))
        down[:span, node] = True
        acts[:inspect, node, 0] = 1
        acts[inspect:span, node, 3] = 1
    return plan, channels
