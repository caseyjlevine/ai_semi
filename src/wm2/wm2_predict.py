"""WM2 predictions for the gate and live agents: filter health, roll out under an
action, score lots, quantify ensemble disagreement, and attribute stage blame.

- **Intervention** (``scoring.intervention.Predictor``): filter every entity's health to
  the decision time, run the flow model (B) under the action, roll the health states
  (A) forward with the action's channels and B's wafers processed as drivers, and sum
  ``wafers etched x P(fail)`` from the lot head (C) over the cohort. P(fail) is
  averaged over the recent product x supplier mix.
- **Inspect and repair**: the repair happens only if the inspection finds a fault.
  WM2's belief that it will is the share of ensemble members in which the entity is
  out of spec during the inspection (fail probability at least ``loss_start_prob``
  above the median of its type). The prediction is then
  :func:`~wm2.wm2_repair.mix_repair` of the repaired and inspection-only
  plans, the same mix WM0/WM1 use.
- **Lot yield** (``wm2_gate.LotPredictor``): P(fail) of each pending lot from the
  filtered states of its deposition tool, scanner and chamber, with its age.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from wm2 import wm2_repair
from wm2.wm2_data import LineEpisode, product_family
from wm2.wm2_events import (
    AGE_SCALE_H,
    EpisodeTensors,
    active_model_types,
    n_drivers,
    window_inputs,
)
from wm2.wm2_flow import action_plan, estimate_flow, simulate
from wm2.wm2_model import load_member


def depth_fail_thresholds(sim_config: dict[str, Any]) -> dict[str, float]:
    """|Depth deviation| (fraction) beyond which a wafer fails sort, per product.

    Returns:
        Product family -> threshold (fraction of the target depth).
    """
    spec = sim_config["spec"]
    start, full = spec["depth_dev_start_frac"], spec["depth_dev_full_frac"]
    line = spec["wafer_pass_die_yield"]
    out = {}
    for name, product in sim_config["products"].items():
        lost = max(0.0, 1.0 - line / product["base_die_yield"])
        out[product_family(name)] = product["spec_scale"] * (
            start + lost * (full - start)
        )
    return out


def depth_fail_prob(mean, sd, threshold):
    """P(|D| > threshold) for D ~ Normal(mean, sd), elementwise (torch tensors)."""
    import torch

    normal = torch.distributions.Normal(mean, sd)
    return normal.cdf(-threshold) + 1.0 - normal.cdf(threshold)


class WM2Predictor:
    """An ensemble of trained members applied to one episode.

    Args:
        members: Trained members (:func:`wm2.wm2_model.train_member`).
        line: The episode's line graph (all access is cut at the decision time).
        tensors: Its :class:`~wm2.wm2_events.EpisodeTensors`.
        horizon_h: Cohort window, hours (the intervention check's ``horizon_h``).
        max_drain_h: Longest drain after the cohort window, hours.
        clean_h: Wet-clean duration, hours.
        repair_h: Repair duration after a positive inspection, hours.
        loss_start_prob: Excess per-wafer fail probability that counts as out of spec.
        depth_link: Product family -> |depth deviation| threshold (before switch).
        cd_link: Product family -> |ADI CD deviation| threshold for scanner exposure.
        gauge_biases: Gauge biases from :func:`~wm2.wm2_gauge.estimate_gauge_bias`.
    """

    def __init__(
        self,
        members: list[dict[str, Any]],
        line: LineEpisode,
        tensors: EpisodeTensors,
        horizon_h: float,
        max_drain_h: float,
        clean_h: float,
        repair_h: float,
        *,
        loss_start_prob: float,
        depth_link: dict[str, float] | None = None,
        cd_link: dict[str, float] | None = None,
        gauge_biases: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        import torch

        self.torch = torch
        self.kinds = active_model_types(tensors)
        self.has_litho = "litho" in self.kinds
        self.gauge_biases = gauge_biases or {}
        self._depth_thr = None
        if depth_link:
            mean = float(np.mean(list(depth_link.values())))
            self._depth_thr = torch.tensor(
                [depth_link.get(p, mean) for p in tensors.products], dtype=torch.float32
            )
            self._depth_scale = members[0]["depth_scale"]
        self._cd_thr = None
        cd_scale = members[0].get("cd_scale")
        if (
            cd_link
            and self.has_litho
            and cd_scale is not None
            and np.all(np.isfinite(cd_scale))
        ):
            mean_cd = float(np.mean(list(cd_link.values())))
            self._cd_thr = torch.tensor(
                [cd_link.get(p, mean_cd) for p in tensors.products], dtype=torch.float32
            )
            self._cd_scale = cd_scale
        self.nets = [load_member(m) for m in members]
        self.window_h = int(members[0]["config"]["window_h"])
        self.line, self.tensors = line, tensors
        self.horizon_h, self.max_drain_h = int(horizon_h), int(max_drain_h)
        self.clean_h, self.repair_h = clean_h, repair_h
        self.loss_start_prob = loss_start_prob
        self._filtered: dict[int, list[dict]] = {}
        self._window_states: dict[int, tuple[int, list[dict]]] = {}

    # ------------------------------------------------------------- filtering
    def filtered_window(self, as_of_h: float) -> tuple[int, list[dict]]:
        """``(start_hour, [type -> steps x nodes x hidden per member])``."""
        cutoff = int(np.floor(as_of_h))
        if cutoff not in self._window_states:
            start = max(0, cutoff - self.window_h)
            inputs = window_inputs(self.tensors, start, cutoff, cutoff)
            batch = {k: self.torch.tensor(v[:, None]) for k, v in inputs.items()}
            with self.torch.no_grad():
                out = []
                for net in self.nets:
                    states = net.run(batch)
                    out.append({k: states[k][:, 0] for k in self.kinds})
            self._window_states[cutoff] = (start, out)
        return self._window_states[cutoff]

    def filtered(self, as_of_h: float) -> list[dict]:
        """Per member: type -> nodes x hidden, the state after the last full hour."""
        cutoff = int(np.floor(as_of_h))
        if cutoff not in self._filtered:
            _, win = self.filtered_window(as_of_h)
            self._filtered[cutoff] = [
                {
                    k: s[k][-1]
                    if len(s[k])
                    else self.torch.zeros(
                        (self.tensors.events[k].shape[1], net_s.shape[-1])
                    )
                    for k, net_s in s.items()
                }
                for s in win
            ]
        return self._filtered[cutoff]

    def _fail_prob(
        self,
        net,
        h_dep,
        age_dep,
        h_etch,
        age_etch,
        product,
        supplier,
        h_litho=None,
        age_litho=None,
    ):
        torch = self.torch
        product = torch.tensor(np.array(product, dtype=np.int64))
        a_litho = (
            torch.tensor(np.array(age_litho, dtype=np.float32))
            if age_litho is not None
            else None
        )
        z = net.logits(
            h_dep,
            torch.tensor(np.array(age_dep, dtype=np.float32)),
            h_etch,
            torch.tensor(np.array(age_etch, dtype=np.float32)),
            product,
            torch.tensor(np.array(supplier, dtype=np.int64)),
            h_litho=h_litho,
            age_litho=a_litho,
        )
        fail_z, depth_z = z[:, 0], z[:, 1]
        if self._depth_thr is None:
            prob = torch.sigmoid(fail_z)
        else:
            centre, spread = self._depth_scale
            prob = depth_fail_prob(
                centre + spread * depth_z,
                spread * torch.exp(net.log_sd_depth),
                self._depth_thr[product],
            )
        if self._cd_thr is not None and self.has_litho and h_litho is not None:
            c_cd, s_cd = self._cd_scale
            p_cd = depth_fail_prob(
                c_cd + s_cd * z[:, 3],
                s_cd * torch.exp(net.log_sd_cd),
                self._cd_thr[product],
            )
            prob = torch.maximum(prob, p_cd)
        return prob

    # ------------------------------------------------------------- lot yield
    def lot_predictor(self):
        """``(data, snap, pending) -> P(fail)`` per pending lot (ensemble mean)."""

        def predict(data, snap, pending):
            if pending.empty:
                return np.zeros(0)
            states = self.filtered(snap.as_of_h)
            lots = self.tensors.lots.set_index("lot_id")
            rows = lots.reindex(pending["lot_id"])
            ok = rows["dep_node"].notna().to_numpy()
            if self.has_litho and "litho_node" in rows.columns:
                ok = ok & rows["litho_node"].notna().to_numpy()
            result = np.full(len(pending), np.nan)
            rows = rows[ok]
            if rows.empty:
                return result
            age_d = np.maximum(snap.as_of_h - rows["dep_hour"].to_numpy(float), 0)
            age_e = np.maximum(snap.as_of_h - rows["etch_hour"].to_numpy(float), 0)
            age_d, age_e = age_d / AGE_SCALE_H, age_e / AGE_SCALE_H
            dep = rows["dep_node"].to_numpy(int).copy()
            etch = rows["etch_node"].to_numpy(int).copy()
            litho = rows["litho_node"].to_numpy(int).copy() if self.has_litho else None
            age_l = (
                np.maximum(snap.as_of_h - rows["litho_hour"].to_numpy(float), 0)
                / AGE_SCALE_H
                if self.has_litho
                else None
            )
            with self.torch.no_grad():
                probs = [
                    self._fail_prob(
                        net,
                        s["dep"][dep],
                        age_d,
                        s["etch"][etch],
                        age_e,
                        rows["product_idx"].to_numpy(int),
                        rows["supplier_idx"].to_numpy(int),
                        h_litho=s["litho"][litho] if litho is not None else None,
                        age_litho=age_l,
                    ).numpy()
                    for net, s in zip(self.nets, states, strict=True)
                ]
            result[ok] = np.mean(probs, axis=0)
            return result

        return predict

    # ---------------------------------------------------------- intervention
    def _mix(self, as_of_h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Product and supplier indices and weights of the recent start mix."""
        line = self.line.snapshot(as_of_h).line
        names = self.line.line_names
        row = line[max(0, int(np.floor(as_of_h)) - 1)]
        products, suppliers = self.tensors.products, self.tensors.suppliers
        p_share = np.array(
            [
                row[names.index(f"share_{p}")] if f"share_{p}" in names else 0.0
                for p in products
            ]
        )
        s_share = np.array(
            [
                row[names.index(f"share_{s}")] if f"share_{s}" in names else 0.0
                for s in suppliers
            ]
        )
        p_share = np.nan_to_num(p_share)
        s_share = np.nan_to_num(s_share)
        p_share = (
            p_share / p_share.sum() if p_share.sum() > 0 else p_share + 1 / len(p_share)
        )
        s_share = (
            s_share / s_share.sum() if s_share.sum() > 0 else s_share + 1 / len(s_share)
        )
        pi, si = np.meshgrid(
            np.arange(len(products)), np.arange(len(suppliers)), indexing="ij"
        )
        weights = (p_share[:, None] * s_share[None, :]).ravel()
        keep = weights > 0
        return pi.ravel()[keep], si.ravel()[keep], weights[keep]

    def _rollout(self, as_of_h: float, plans: list[tuple[str, int, str, float]]):
        """Flows under each plan, and per member the health states rolled out."""
        torch = self.torch
        state = estimate_flow(self.line, as_of_h)
        n_dep, n_etch = state.route.shape
        n_litho = len(state.litho_share) if state.litho_share is not None else 0
        flows, drivers = [], []
        for entity_type, node, kind, hours in plans:
            plan, channels = action_plan(
                entity_type, node, kind, hours, self.clean_h, self.repair_h,
                n_dep, n_etch, n_litho,
            )  # fmt: skip
            result = simulate(state, plan, self.horizon_h, self.max_drain_h)
            flows.append(result)
            drivers.append(self._drivers(result, channels))
        length = max(len(f.etched) for f in flows)
        inputs = {}
        for kind in self.kinds:
            width = self.tensors.events[kind].shape[2]
            n_nodes = self.tensors.events[kind].shape[1]
            arr = np.zeros(
                (length, len(plans), n_nodes, width + n_drivers()), np.float32
            )
            for b, drv in enumerate(drivers):
                arr[: len(drv[kind]), b, :, width:] = drv[kind]
            inputs[kind] = torch.tensor(arr)
        unrepaired_types = set()
        if self.has_litho:
            acts_df = self.line.actions
            for kind in self.kinds:
                seen = (
                    (acts_df["type"] == kind) & (acts_df["channel"] == "repair")
                ).sum()
                if seen == 0:
                    unrepaired_types.add(kind)
        rolled = []
        with torch.no_grad():
            for net, h0 in zip(self.nets, self.filtered(as_of_h), strict=True):
                start = {k: h0[k][None].repeat(len(plans), 1, 1) for k in self.kinds}
                states = net.run(inputs, h0=start)
                if unrepaired_types:
                    for b, (etype, node, akind, hrs) in enumerate(plans):
                        if (
                            akind == wm2_repair.REPAIR_KIND
                            and etype in unrepaired_types
                            and states[etype].shape[2] >= 2
                        ):
                            done = min(int(np.ceil(hrs + self.repair_h)), length)
                            if done < length:
                                peers = [
                                    j
                                    for j in range(states[etype].shape[2])
                                    if j != node
                                ]
                                states[etype][done:, b, node] = (
                                    states[etype][done:, b, peers].median(dim=1).values
                                )
                rolled.append(states)
        return state, flows, rolled

    def _expected(self, as_of_h: float, flows, rolled) -> np.ndarray:
        """Ensemble-mean cohort wafers lost per plan from :meth:`_rollout`."""
        pi, si, weights = self._mix(as_of_h)
        lost = np.zeros(len(flows))
        with self.torch.no_grad():
            for net, states in zip(self.nets, rolled, strict=True):
                for b, flow in enumerate(flows):
                    lost[b] += self._lost(net, states, b, flow, pi, si, weights)
        return lost / len(self.nets)

    def expected_lost(self, as_of_h: float, plans: list[tuple[str, int, str, float]]):
        """Expected cohort wafers lost under each plan ``(type, node, kind, hours)``."""
        _, flows, rolled = self._rollout(as_of_h, plans)
        return self._expected(as_of_h, flows, rolled)

    def _node_fail(self, net, states, hour, b, entity_type, state, mix):
        """Per-wafer fail probability of every node of ``entity_type`` at one hour."""
        pi, si, weights = mix
        dep_w = state.dep_share
        etch_w = dep_w @ state.route
        h_dep, h_etch = states["dep"][hour, b], states["etch"][hour, b]
        n_dep, n_etch, m = len(h_dep), len(h_etch), len(weights)
        if not self.has_litho:
            d, c, j = (
                g.ravel().copy()
                for g in np.meshgrid(
                    np.arange(n_dep), np.arange(n_etch), np.arange(m), indexing="ij"
                )
            )
            prob = self._fail_prob(
                net,
                h_dep[d],
                np.zeros(len(d)),
                h_etch[c],
                np.zeros(len(d)),
                pi[j],
                si[j],
            ).numpy()
            prob = (prob.reshape(n_dep, n_etch, m) * weights[None, None, :]).sum(axis=2)
            return dep_w @ prob if entity_type == "etch" else prob @ etch_w
        h_litho = states["litho"][hour, b]
        n_litho = len(h_litho)
        litho_w = state.litho_share
        assert litho_w is not None
        d, s, c, j = (
            g.ravel().copy()
            for g in np.meshgrid(
                np.arange(n_dep),
                np.arange(n_litho),
                np.arange(n_etch),
                np.arange(m),
                indexing="ij",
            )
        )
        prob = self._fail_prob(
            net,
            h_dep[d],
            np.zeros(len(d)),
            h_etch[c],
            np.zeros(len(d)),
            pi[j],
            si[j],
            h_litho=h_litho[s],
            age_litho=np.zeros(len(d)),
        ).numpy()
        prob = (
            prob.reshape(n_dep, n_litho, n_etch, m) * weights[None, None, None, :]
        ).sum(axis=3)
        if entity_type == "dep":
            return np.einsum("dsc,s,c->d", prob, litho_w, etch_w)
        if entity_type == "litho":
            return np.einsum("dsc,d,c->s", prob, dep_w, etch_w)
        return np.einsum("dsc,d,s->c", prob, dep_w, litho_w)

    def inspect_repair(
        self, as_of_h: float, entity_type: str, node: int, hours: float
    ) -> tuple[float, float]:
        """Expected wafers lost under ``hours`` inspection, and P(repair)."""
        plans = [
            (entity_type, node, wm2_repair.REPAIR_KIND, hours),
            (entity_type, node, "hold", hours),
        ]
        state, flows, rolled = self._rollout(as_of_h, plans)
        inspect = max(int(np.ceil(hours)), 1)
        mix = self._mix(as_of_h)
        with self.torch.no_grad():
            node_fail = np.array(
                [
                    [
                        self._node_fail(net, states, h, 1, entity_type, state, mix)
                        for h in range(inspect)
                    ]
                    for net, states in zip(self.nets, rolled, strict=True)
                ]
            )
        if node_fail.shape[2] >= 2:
            p = wm2_repair.out_of_spec_prob(node_fail, node, self.loss_start_prob)
        else:
            p = float((node_fail[:, :, 0] >= self.loss_start_prob).any(axis=1).mean())
        repaired, unrepaired = self._expected(as_of_h, flows, rolled)
        return wm2_repair.mix_repair(p, float(repaired), float(unrepaired)), p

    def _drivers(self, result, channels) -> dict[str, np.ndarray]:
        """Action channels plus log1p(wafers processed)/scale, per hour and node."""
        hours = len(result.etched)
        out = {}
        processed: dict[str, np.ndarray] = {
            "dep": result.deposited,
            "etch": result.etched.sum(axis=1),
        }
        if self.has_litho and result.exposed is not None:
            processed["litho"] = result.exposed
        for kind in self.kinds:
            n_nodes = processed[kind].shape[1]
            acts = np.zeros((hours, n_nodes, 4), np.float32)
            span = min(hours, len(channels[kind]))
            acts[:span] = channels[kind][:span]
            proc = (
                np.log1p(processed[kind])[:, :, None]
                / self.tensors.processed_scale[kind]
            )
            out[kind] = np.concatenate([acts, proc.astype(np.float32)], axis=2)
        return out

    def _lost(self, net, states, b, flow, pi, si, weights) -> float:
        """Sum over hours and paths of wafers x mix-mean P(fail)."""
        m = len(weights)
        if not self.has_litho or flow.etched_by_litho is None:
            etched = flow.etched
            h_idx, d_idx, c_idx = np.nonzero(etched > 1e-9)
            if len(h_idx) == 0:
                return 0.0
            rep = np.repeat(np.arange(len(h_idx)), m)
            prob = self._fail_prob(
                net,
                states["dep"][h_idx[rep], b, d_idx[rep]],
                np.zeros(len(rep)),
                states["etch"][h_idx[rep], b, c_idx[rep]],
                np.zeros(len(rep)),
                np.tile(pi, len(h_idx)),
                np.tile(si, len(h_idx)),
            ).numpy()
            mix_prob = (prob.reshape(len(h_idx), m) * weights[None, :]).sum(axis=1)
            return float((etched[h_idx, d_idx, c_idx] * mix_prob).sum())
        etched_3d = flow.etched_by_litho
        h_idx, d_idx, s_idx, c_idx = np.nonzero(etched_3d > 1e-9)
        if len(h_idx) == 0:
            return 0.0
        rep = np.repeat(np.arange(len(h_idx)), m)
        prob = self._fail_prob(
            net,
            states["dep"][h_idx[rep], b, d_idx[rep]],
            np.zeros(len(rep)),
            states["etch"][h_idx[rep], b, c_idx[rep]],
            np.zeros(len(rep)),
            np.tile(pi, len(h_idx)),
            np.tile(si, len(h_idx)),
            h_litho=states["litho"][h_idx[rep], b, s_idx[rep]],
            age_litho=np.zeros(len(rep)),
        ).numpy()
        mix_prob = (prob.reshape(len(h_idx), m) * weights[None, :]).sum(axis=1)
        return float((etched_3d[h_idx, d_idx, s_idx, c_idx] * mix_prob).sum())

    def intervention_predictor(self):
        """Expected cohort wafers lost per action (``scoring.intervention``)."""
        ids = {
            kind: {rid: i for i, rid in enumerate(self.tensors.released_ids[kind])}
            for kind in self.kinds
        }
        cache: dict[tuple, float] = {}

        def predict(data, as_of_h, entity, entity_type, spec):
            node = ids.get(entity_type, {}).get(entity)
            if node is None:
                return {"wafers_lost": 0.0}
            key = (as_of_h, entity_type, node, spec.kind, spec.hours)
            if key not in cache:
                if spec.kind == wm2_repair.REPAIR_KIND:
                    lost, _ = self.inspect_repair(
                        as_of_h, entity_type, node, spec.hours
                    )
                else:
                    plan = (entity_type, node, spec.kind, spec.hours)
                    lost = float(self.expected_lost(as_of_h, [plan])[0])
                cache[key] = lost
            return {"wafers_lost": cache[key]}

        return predict

    # ------------------------------------------------- diagnostics & uncertainty
    def _member_node_stats(
        self, as_of_h: float, node_type: str, node: int
    ) -> tuple[float, float, float]:
        """``(mean_fail_prob, prob_spread, z_spread)`` across ensemble members."""
        torch = self.torch
        state = estimate_flow(self.line, as_of_h)
        mix = self._mix(as_of_h)
        filtered = self.filtered(as_of_h)
        col = 3 if (node_type == "litho" and self.has_litho) else 1
        probs, zs = [], []
        with torch.no_grad():
            for net, s in zip(self.nets, filtered, strict=True):
                wrapped = {k: v[None, None] for k, v in s.items()}
                nf = self._node_fail(net, wrapped, 0, 0, node_type, state, mix)
                probs.append(float(nf[node]))
                inp = torch.cat([s[node_type][node : node + 1], torch.zeros((1, 1))], 1)
                head_out = net.heads[node_type](inp)[0]
                zs.append(float(head_out[col]))
        return float(np.mean(probs)), float(np.std(probs)), float(np.std(zs))

    def _stage_blame(
        self, as_of_h: float, node_type: str, node: int
    ) -> tuple[dict[str, float], str]:
        """Additive stage blame ``(dep, litho, etch, gauge)`` on recent lots of node."""
        torch = self.torch
        snap = self.line.snapshot(as_of_h)
        lots = snap.lots
        col_name = f"{node_type}_node"
        recent = (
            lots[(lots[col_name] == node) & (lots["start_h"] > as_of_h - 48.0)]
            if col_name in lots.columns
            else pd.DataFrame()
        )
        if recent.empty and col_name in lots.columns:
            recent = lots[lots[col_name] == node].tail(20)
        filtered = self.filtered(as_of_h)
        scores = {"dep": 0.0, "litho": 0.0, "etch": 0.0, "gauge": 0.0}
        culprit_note = ""
        with torch.no_grad():
            for stage in self.kinds:
                s_col = f"{stage}_node"
                nodes_used = (
                    recent[s_col][recent[s_col] >= 0].to_numpy(int)
                    if (len(recent) and s_col in recent.columns)
                    else np.array([node] if stage == node_type else [], dtype=int)
                )
                if len(nodes_used) == 0:
                    continue
                target_idx = 3 if (stage == "litho" and self.has_litho) else 1
                mags = []
                by_node = np.zeros(self.tensors.events[stage].shape[1])
                for net, st in zip(self.nets, filtered, strict=True):
                    n_s = len(st[stage])
                    inp = torch.cat([st[stage], torch.zeros((n_s, 1))], 1)
                    vals = net.heads[stage](inp)[:, target_idx].numpy()
                    med = float(np.median(vals)) if len(vals) > 1 else 0.0
                    dev = np.abs(vals - med)
                    by_node += dev / len(self.nets)
                    mags.append(float(np.mean(dev[nodes_used])))
                scores[stage] = float(np.mean(mags))
                if stage != node_type and len(nodes_used):
                    counts = np.bincount(nodes_used, minlength=len(by_node))
                    top_n = int(np.argmax(counts * by_node))
                    rid = self.tensors.released_ids[stage][top_n]
                    if by_node[top_n] > 0.25 and not culprit_note:
                        culprit_note = f"upstream {stage} {rid}"
        if self.gauge_biases:
            best_g = max(
                self.gauge_biases.items(), key=lambda kv: abs(kv[1]["bias_dev"])
            )
            g_id, g_info = best_g
            scores["gauge"] = float(
                abs(g_info["bias_dev"]) / max(g_info["sigma_dev"], 1e-3)
            )
            if scores["gauge"] > max(scores["dep"], scores["litho"], scores["etch"]):
                culprit_note = f"gauge {g_id} bias={g_info['bias_dev']:+.4f}"
        total = sum(scores.values())
        if total > 1e-6:
            scores = {k: round(v / total, 3) for k, v in scores.items()}
        else:
            scores = {k: (1.0 if k == node_type else 0.0) for k in scores}
        return scores, culprit_note

    def diagnose_entity(
        self, as_of_h: float, entity_id: str, node_type: str, inspect_h: float
    ) -> dict[str, Any]:
        """Full counterfactual, uncertainty, pending-lot and blame summary."""
        ids = self.tensors.released_ids.get(node_type, [])
        if entity_id not in ids:
            return {"fitted": True, "covered": False}
        node = ids.index(entity_id)
        plans = [
            (node_type, node, "none", 0.0),
            (node_type, node, "hold", inspect_h),
            (node_type, node, "reroute", inspect_h),
            (node_type, node, "reroute", 12.0),
        ]
        if node_type == "etch":
            plans.append((node_type, node, "wet_clean", 0.0))
        lost = self.expected_lost(as_of_h, plans)
        lost_insp, p_oos = self.inspect_repair(as_of_h, node_type, node, inspect_h)
        mean_p, p_std, z_std = self._member_node_stats(as_of_h, node_type, node)
        blame, note = self._stage_blame(as_of_h, node_type, node)
        snap = self.line.snapshot(as_of_h)
        pending = snap.lots[(snap.lots["etch_node"] >= 0) & snap.lots["fail"].isna()]
        col = f"{node_type}_node"
        mine = (
            pending[pending[col] == node] if col in pending.columns else pd.DataFrame()
        )
        n_pend, mean_pf, max_pf, top_lot = len(mine), 0.0, 0.0, ""
        if n_pend:
            pf = self.lot_predictor()(None, snap, mine)
            valid = np.isfinite(pf)
            if valid.any():
                mean_pf = float(np.nanmean(pf))
                idx = int(np.nanargmax(pf))
                max_pf = float(pf[idx])
                top_lot = str(mine["lot_id"].iloc[idx])
        return {
            "fitted": True,
            "covered": True,
            "wafers_at_risk": round(max(float(lost[0] - lost_insp), 0.0), 2),
            "out_of_spec_prob": round(float(p_oos), 3),
            "hold_saved": round(float(lost[0] - lost[1]), 2),
            "reroute_2h_saved": round(float(lost[0] - lost[2]), 2),
            "reroute_12h_saved": round(float(lost[0] - lost[3]), 2),
            "wet_clean_saved": round(float(lost[0] - lost[4]), 2)
            if node_type == "etch"
            else 0.0,
            "mean_fail_prob": round(mean_p, 4),
            "spread": round(z_std, 4),
            "prob_spread": round(p_std, 4),
            "n_pending": int(n_pend),
            "mean_p_fail": round(mean_pf, 4),
            "max_p_fail": round(max_pf, 4),
            "top_lot": top_lot,
            "blame": blame,
            "note": note,
        }

    def wafer_uncertainty(
        self, as_of_h: float, chamber_id: str, recent_wafers: pd.DataFrame
    ) -> np.ndarray:
        """Per-wafer ensemble disagreement score on ``recent_wafers``."""
        etch_ids = self.tensors.released_ids.get("etch", [])
        if recent_wafers.empty or chamber_id not in etch_ids:
            return np.zeros(len(recent_wafers))
        c_node = etch_ids.index(chamber_id)
        start, win = self.filtered_window(as_of_h)
        n_steps = len(win[0]["etch"])
        if n_steps == 0:
            return np.zeros(len(recent_wafers))
        end_col = "end_h" if "end_h" in recent_wafers.columns else "known_at_h"
        hours = np.clip(
            np.floor(recent_wafers[end_col].to_numpy(float)).astype(int) - start,
            0,
            n_steps - 1,
        )
        lots = self.tensors.lots.set_index("lot_id")
        rows = lots.reindex(recent_wafers["lot_id"])
        dep = rows["dep_node"].fillna(0).to_numpy(int).clip(min=0)
        prod = rows["product_idx"].fillna(0).to_numpy(int).clip(min=0)
        sup = rows["supplier_idx"].fillna(0).to_numpy(int).clip(min=0)
        litho = (
            rows["litho_node"].fillna(0).to_numpy(int).clip(min=0)
            if self.has_litho and "litho_node" in rows.columns
            else None
        )
        d_hours = np.clip(
            rows["dep_hour"].fillna(start).to_numpy(int) - start, 0, n_steps - 1
        )
        l_hours = (
            np.clip(
                rows["litho_hour"].fillna(start).to_numpy(int) - start, 0, n_steps - 1
            )
            if litho is not None
            else None
        )
        torch = self.torch
        zs, ps = [], []
        zeros = np.zeros(len(recent_wafers), dtype=np.float32)
        with torch.no_grad():
            for net, s in zip(self.nets, win, strict=True):
                hd = s["dep"][d_hours, dep]
                he = s["etch"][hours, c_node]
                hl = s["litho"][l_hours, litho] if litho is not None else None
                logits = net.logits(
                    hd,
                    torch.tensor(zeros),
                    he,
                    torch.tensor(zeros),
                    torch.tensor(prod, dtype=torch.int64),
                    torch.tensor(sup, dtype=torch.int64),
                    h_litho=hl,
                    age_litho=torch.tensor(zeros) if hl is not None else None,
                )
                zs.append(logits[:, 1].numpy())
                ps.append(
                    self._fail_prob(
                        net, hd, zeros, he, zeros, prod, sup,
                        h_litho=hl, age_litho=zeros if hl is not None else None,
                    ).numpy()
                )  # fmt: skip
        return np.std(zs, axis=0) + 2.0 * np.std(ps, axis=0)

    def line_summary(self, as_of_h: float, inspect_h: float) -> dict[str, Any]:
        """Compact summary of top-risk entities, uncertainty and pending lots."""
        type_label = {"dep": "dep_tool", "litho": "scanner", "etch": "etch_chamber"}
        snap = self.line.snapshot(as_of_h)
        candidates = []
        chamber_unc: dict[str, dict[str, float]] = {}
        for kind in self.kinds:
            rids = self.tensors.released_ids[kind]
            proc_idx = self.line.features[kind].index("processed")
            lo = max(0, int(np.floor(as_of_h)) - 24)
            recent_proc = np.nan_to_num(
                snap.x[kind][lo : int(np.floor(as_of_h)), :, proc_idx]
            )
            wph = recent_proc.mean(axis=0) if len(recent_proc) else np.zeros(len(rids))
            for node, rid in enumerate(rids):
                mean_p, p_std, z_std = self._member_node_stats(as_of_h, kind, node)
                if kind == "etch":
                    chamber_unc[rid] = {
                        "spread": float(z_std + 2.0 * p_std),
                        "wph": float(max(wph[node], 0.1)),
                    }
                candidates.append(
                    (mean_p * max(float(wph[node]), 0.5), kind, node, rid, z_std)
                )
        candidates.sort(key=lambda x: -x[0])
        top_risk = []
        pred = self.intervention_predictor()
        from types import SimpleNamespace

        for _, kind, _, rid, z_std in candidates[:4]:
            none_l = pred(
                None, as_of_h, rid, kind, SimpleNamespace(kind="none", hours=0.0)
            )["wafers_lost"]
            insp_l = pred(
                None,
                as_of_h,
                rid,
                kind,
                SimpleNamespace(kind="inspect_repair", hours=inspect_h),
            )["wafers_lost"]
            at_risk = max(none_l - insp_l, 0.0)
            if at_risk >= 0.5:
                blame, _ = self._stage_blame(
                    as_of_h, kind, self.tensors.released_ids[kind].index(rid)
                )
                top_stage = max(blame, key=blame.get)
                top_risk.append(
                    {
                        "entity_id": rid,
                        "entity_type": type_label[kind],
                        "wafers_at_risk": round(at_risk, 1),
                        "spread": round(z_std, 3),
                        "blame": top_stage,
                    }
                )
        top_risk.sort(key=lambda d: -d["wafers_at_risk"])
        pending = snap.lots[(snap.lots["etch_node"] >= 0) & snap.lots["fail"].isna()]
        top_pending = []
        if len(pending):
            pf = self.lot_predictor()(None, snap, pending)
            valid = np.flatnonzero(np.isfinite(pf))
            order = valid[np.argsort(-pf[valid])[:3]]
            top_pending = [
                {
                    "lot_id": str(pending["lot_id"].iloc[i]),
                    "p_fail": round(float(pf[i]), 3),
                }
                for i in order
            ]
        return {
            "top_risk": top_risk[:3],
            "pending_fail": top_pending,
            "chamber_uncertainty": chamber_unc,
            "gauge_bias": {
                g: round(info["bias_dev"], 4) for g, info in self.gauge_biases.items()
            },
        }
