"""The notebook, executed top to bottom on one small synthetic run file (no LLM,
no results folder, no network beyond the demo's own local address)."""

from __future__ import annotations

import importlib.util
import json
import os
from types import SimpleNamespace

import pytest

from ai_semi.config import ROOT

spec = importlib.util.spec_from_file_location(
    "build_notebook", ROOT / "scripts" / "build_notebook.py"
)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)
PHASES = [
    "1 Business understanding",
    "2 Data understanding",
    "3 Data preparation",
    "4 Modeling",
    "5 Evaluation",
    "6 Deployment",
]


def tiny_run() -> dict:
    """A two-day, three-arm run file with one fault, one agent claim and its checks."""
    meta = {"run_id": "tiny", "arms": ["status_quo", "human", "agents"], "days": 2}
    meta |= {"count_from_h": None, "horizon_h": 48.0, "scenario": "s", "seed": 1}
    meta |= {"model": "stub", "samples_arm": "agents"}
    steps = [
        {"t_h": float(h), "arm": "status_quo", "source": "line", "kind": "step"}
        | {"data": {"rows": {"sensor": 10, "sort": h % 3}, "maintenance": []}}
        for h in range(48)
    ]
    claim = {"claim_id": 1, "role": "test", "entity_id": "C1", "words": "C1 moved"}
    checks = [
        {"claim_id": 1, "window_start_h": a, "window_end_h": a + 8.0, "n": 9, "z": z}
        | {"e": e, "e_value": v, "threshold": 20.0, "null_n": 5, "decision": d}
        for a, z, e, v, d in (
            (20.0, 2.5, 4.0, 4.0, "open"), (28.0, 3.1, 6.0, 24.0, "accept")
        )
    ]  # fmt: skip
    agents = [{"t_h": 19.0, "kind": "claim", "data": claim}]
    agents += [{"t_h": c["window_end_h"], "kind": "check", "data": c} for c in checks]
    events = steps + [e | {"arm": "agents", "source": "checker"} for e in agents]
    events.sort(key=lambda e: e["t_h"])

    def arm(found: bool, wafers: int, saving: dict) -> dict:
        lost = [10.0 + i for i in range(wafers)]
        out = {"detected": [found], "wafers": [wafers], "lost_t_h": lost}
        return out | {"wrong_inspections": 0, "false_leads": 1, "saving": saving}

    saved = {"saved": {"low": 1000.0, "high": 2000.0}}
    score = {
        "status_quo": arm(False, 30, {"reference": True}),
        "human": arm(True, 12, saved),
        "agents": arm(True, 9, saved),
    }
    fault = {"type": "single_bad_chamber", "entity_id": "C1", "onset_h": 10.0}
    fault |= {"first_hit_h": 10.2, "end_h": 40.0, "sort_h": 30.0, "size_nm": 1.5}
    truth = {"faults": [fault], "culprits": ["C1"], "lost": [], "mix_switch_h": []}
    rule = {"key": "human.one_at_a_time", "value": True}
    inputs = [{"id": "methods", "title": "Methods", "fields": [rule]}]
    doc = {"meta": meta, "events": events, "score": score, "truth": truth}
    return doc | {"inputs": inputs}


def test_the_notebook_runs_top_to_bottom_on_one_small_run_file(tmp_path, monkeypatch):
    (tmp_path / "runs" / "tiny").mkdir(parents=True)
    (tmp_path / "runs" / "tiny" / "explorer_run.json").write_text(
        json.dumps(tiny_run())
    )
    config = tmp_path / "notebook.toml"
    head = f'folder = "{tmp_path / "runs"}"\nexample = "tiny"\n'
    config.write_text(head + '\n[runs.tiny]\nlabel = "Tiny run"\nscore = "made up"\n')
    monkeypatch.setenv("NOTEBOOK_RUNS", str(config))
    book = build.execute(build.notebook(), ROOT / "notebooks")
    heads = [c.source.splitlines()[0] for c in book.cells if c.cell_type == "markdown"]
    assert [h.removeprefix("## ") for h in heads[1:]] == PHASES
    outputs = [o for c in book.cells if c.cell_type == "code" for o in c.outputs]
    assert not [o for o in outputs if o.output_type == "error"]
    printed = "".join(o.get("text", "") for o in outputs if o.output_type == "stream")
    assert "1 runs read from" in printed and "The demo started at http" in printed
    assert "and has stopped (a build)." in printed  # the build stops the demo
    assert "claim 1 by test on C1 (single_bad_chamber)" in printed
    assert "The longest decided claim took 2 windows, accepted: C1 moved" in printed
    tables = "".join(o.get("data", {}).get("text/html", "") for o in outputs)
    assert "rule 2: an engineer per tool, one alarm at a time" in tables
    pictures = [o for o in outputs if "image/png" in o.get("data", {})]
    assert len(pictures) == 2  # the timeline and the wafers-lost curve


class _Demo:
    """A stand-in for the Gradio demo that records what the deployment cell calls."""

    local_url = "http://127.0.0.1:7860/"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def launch(self, **_: object) -> None:
        self.calls.append("launch")

    def close(self) -> None:
        self.calls.append("close")


@pytest.mark.parametrize(
    "build_run, calls", [(False, ["launch"]), (True, ["launch", "close"])]
)
def test_deploy_cell_outside_the_build_keeps_the_demo_running(
    monkeypatch, build_run, calls
):
    """A reader who runs the notebook gets a live demo; only a build stops it again."""
    monkeypatch.delenv(build.CLOSE_DEMO, raising=False)
    if build_run:
        monkeypatch.setenv(build.CLOSE_DEMO, "1")
    demo = _Demo()
    app = SimpleNamespace(build=lambda folder: demo)
    exec(build.DEPLOY_CODE, {"app": app, "FOLDER": "runs", "os": os})
    assert demo.calls == calls
