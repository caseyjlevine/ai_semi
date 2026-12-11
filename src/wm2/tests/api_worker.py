"""A child process that serves WM2 calls for the API tests (``test_api.py``).

One child per test session, so torch loads once; a crash inside WM2 kills only the
child, and the test that made the call reports its signal. Reads one JSON request
per line on stdin, ``{"call": name, "args": {...}}``, and writes one JSON line on
stdout, ``{"ok": result}`` or ``{"error": traceback}``. State (the fitted model)
lives here between calls.

The input is the first 100 h of one fixture episode, only the contracted columns.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import traceback

from wm2_fixtures import configs, contract_only, episode

from wm2 import FabConstants, WM2Online
from wm2.tables import Released
from wm2.wm2_model import WM2Config
from wm2.wm2_online import OnlineConfig
from wm2.wm2_predict import depth_fail_thresholds

TINY = WM2Config(window_h=96, rollout_h=48, lookback_h=48, batch=2, steps=1)
ONLINE = OnlineConfig(
    first_refit_h=48.0, refit_every_h=24.0, steps_per_refit=1, cold_steps=2,
    members=2, min_filter_h=12, min_rollout_h=12, min_ref_values=5,
)  # fmt: skip
NOW_H = 100.0
FAB = FabConstants(clean_h=6.0, repair_h=8.0, horizon_h=48.0)
STATE: dict = {}


def _tables() -> dict:
    if "tables" not in STATE:
        released = episode(7311, "single_bad_chamber", 21).cut(as_of_h=NOW_H)
        STATE["tables"] = contract_only(released.tables)
    return STATE["tables"]


def entities() -> dict:
    """One etch chamber and one deposition tool of the input."""
    history = _tables()["lot_history"]
    return {
        "chamber": sorted(history[history["step"] == "etch"]["chamber_id"].unique())[0],
        "dep_tool": sorted(history[history["step"] == "dep"]["tool_id"].unique())[0],
    }


def fit(times: list[float]) -> dict:
    """A fresh model updated at ``times``; the fit statuses and ``fitted`` before and
    after."""
    model = WM2Online(FAB, TINY, ONLINE)
    before = model.fitted(NOW_H)
    log = [model.update(_tables(), t) for t in times]
    STATE["model"] = model
    return {
        "refits": [e["status"] if e else None for e in log],
        "fitted": [before, model.fitted(NOW_H), model.fitted(times[0])],
    }


def predict(path: str, kinds: list[str], hours: float = 12.0) -> dict:
    """Wafers lost under each kind, and wafers at risk, for both entities and a
    scanner, down one path (``flow``, ``depth_head`` or ``fail_head``) of the
    fitted model (restored from its state, which tests the round trip too)."""
    constants = {
        "flow": FAB,
        "depth_head": dataclasses.replace(
            FAB,
            depth_link=depth_fail_thresholds(
                {"spec": configs()["sim_spec"], "products": configs()["sim_products"]}
            ),
        ),
        "fail_head": dataclasses.replace(FAB, min_sorted_lots=0),
    }[path]
    model = WM2Online.from_state(constants, STATE["model"].state())
    if path == "fail_head":  # the switch is decided at a fit; decide it now
        model.switch.decide(NOW_H, Released(_tables()).cut(as_of_h=NOW_H))
    named = {**entities(), "scanner": "S1"}
    types = {"chamber": "etch_chamber", "dep_tool": "dep_tool", "scanner": "scanner"}
    out = {
        f"{label}_{kind}": model.wafers_lost(
            _tables(), NOW_H, entity, types[label], kind, hours
        )
        for label, entity in named.items()
        for kind in kinds
    }
    for label, entity in named.items():
        out[f"{label}_at_risk"] = model.wafers_at_risk(
            _tables(), NOW_H, entity, types[label], 2.0
        )
    return out


CALLS = {"entities": entities, "fit": fit, "predict": predict}


def main() -> None:
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            reply = {"ok": CALLS[request["call"]](**request.get("args", {}))}
        except Exception:  # noqa: BLE001 - reported to the test, which fails
            reply = {"error": traceback.format_exc()}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
