"""One side of the WM2 regression (``test_matches_archive.py``): the archived WM2
(``old``, with the archive's ``src`` on the path) or the standalone one (``new``)
run on the same fixed input. Writes every output to a pickle of plain values.

    python regression_child.py old|new OUT.pkl EPISODE_FOLDER

The input is one fixture episode (in ``lfs/wm2_fixtures/``; the parent passes its
folder, since the old side can't import this repo's config) cut at 250 h. The chain
refits a tiny ensemble daily from 48 h; predictions are made at 250 h from its latest
fit, down every path (learned fail head, depth head through the fab spec), for every
etch chamber and deposition tool under every action, plus the flow heuristic, the lot
predictors and the line snapshot. Torch runs one thread, so both sides train
identically.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

NOW_H = 250.0
SOURCES = ("lot_history", "sensor", "metrology", "defect", "sort", "maintenance")
ACTIONS = [
    ("none", 0.0), ("hold", 12.0), ("reroute", 12.0), ("wet_clean", 0.0),
    ("inspect_repair", 2.0),
]  # fmt: skip
SETTINGS = dict(
    horizon_h=48.0, max_drain_h=48.0, clean_h=6.0, repair_h=8.0, loss_start_prob=0.05
)


def _modules(side: str):
    if side == "old":
        from ai_semi.scoring import wm2_e4
        from ai_semi.tools.data import Released
        from ai_semi.world import wm2_data, wm2_gate, wm2_model, wm2_online, wm2_predict
    else:
        from wm2 import wm2_data, wm2_e4, wm2_gate, wm2_model, wm2_online, wm2_predict
        from wm2.tables import Released
    return Released, wm2_data, wm2_e4, wm2_gate, wm2_model, wm2_online, wm2_predict


def _numpy(state_dict) -> dict[str, np.ndarray]:
    return {k: v.detach().numpy().copy() for k, v in state_dict.items()}


def main(side: str, out: Path, sim_config: dict, episode: Path) -> None:
    torch.set_num_threads(1)
    Released, data_mod, e4, gate, model, online, predict = _modules(side)
    tables = {s: pd.read_parquet(episode / f"{s}.parquet") for s in SOURCES}
    full = Released(tables)
    data = full.cut(as_of_h=NOW_H)
    result: dict = {}

    # The in-run chain, with the switch decided at each fit.
    tiny = model.WM2Config(window_h=96, rollout_h=48, lookback_h=48, batch=2, steps=1)
    cfg = online.OnlineConfig(
        first_refit_h=48.0, refit_every_h=24.0, steps_per_refit=2, cold_steps=3,
        members=2, min_filter_h=12, min_rollout_h=12, min_ref_values=5,
    )  # fmt: skip
    chain, switch = e4.run_wm2_chain(full, NOW_H - 1.0, tiny, cfg, 20)
    result["log"] = [{k: v for k, v in e.items() if k != "seconds"} for e in chain.log]
    result["switch"] = switch.rows
    fit = chain.latest
    result["refs"] = fit.refs.as_dict()
    result["scaler"] = fit.scaler.as_dict()
    result["members"] = [_numpy(m["state_dict"]) for m in fit.members]

    # The line snapshot at the decision time.
    line = data_mod.extract_line(data, fit.refs, int(NOW_H))
    snap = line.snapshot(NOW_H)
    result["snap_x"] = {k: v.copy() for k, v in snap.x.items()}
    result["snap_actions"] = {k: v.copy() for k, v in snap.actions.items()}
    result["snap_line"] = snap.line.copy()
    result["snap_adj"] = {str(k): v.copy() for k, v in snap.adj.items()}
    result["snap_lots"] = snap.lots.reset_index(drop=True)

    # Interventions down each path, and the flow heuristic.
    link = predict.depth_fail_thresholds(sim_config)
    history = data.table("lot_history")
    entities = [
        (c, "etch")
        for c in sorted(history[history["step"] == "etch"]["chamber_id"].unique())
    ] + [
        (d, "dep")
        for d in sorted(history[history["step"] == "dep"]["tool_id"].unique())
    ]
    from types import SimpleNamespace

    paths = {
        "fail_head": online.wm2_predictor(fit, full, NOW_H, **SETTINGS),
        "depth_head": online.wm2_predictor(
            fit, full, NOW_H, **SETTINGS, depth_link=link
        ),
    }
    predictors = {name: p.intervention_predictor() for name, p in paths.items()}
    predictors["flow"] = gate.flow_predictor(48.0, 6.0, 8.0)
    result["interventions"] = {
        name: [
            fn(data, NOW_H, entity, kind, SimpleNamespace(kind=action, hours=hours))
            for entity, kind in entities
            for action, hours in ACTIONS
        ]
        for name, fn in predictors.items()
    }

    # Lot yield: WM2's fail head and the in-run baselines.
    full_lots = data_mod.extract_line(full, fit.refs).snapshot().lots
    pending = gate.pending_lots(snap, full_lots)
    prior = e4.inrun_lot_prior(snap.lots)
    logistic = e4.inrun_logistic(line, NOW_H)
    lot_predictors = {
        "wm2": paths["fail_head"].lot_predictor(),
        "prior": gate.prior_lot_predictor(prior),
        "chamber_recent": gate.chamber_recent_lot_predictor(prior),
    }
    if logistic is not None:
        lot_predictors["logistic"] = gate.logistic_lot_predictor(logistic, prior)
    result["lots"] = {
        name: np.asarray(fn(data, snap, pending), float)
        for name, fn in lot_predictors.items()
    }
    result["line_rates"] = {
        k: v for k, v in gate.line_rates(data).items() if not isinstance(v, float)
    }
    with open(out, "wb") as handle:
        pickle.dump(result, handle)


if __name__ == "__main__":
    import json

    episode = Path(sys.argv[3])
    configs = json.loads((episode.parent / "configs.json").read_text())
    sim = {"spec": configs["sim_spec"], "products": configs["sim_products"]}
    main(sys.argv[1], Path(sys.argv[2]), sim, episode)
