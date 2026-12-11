"""The replay app: its views of a run file, and the Gradio app builds."""

from __future__ import annotations

import importlib.util
import json
import os

import pytest

from ai_semi.config import ROOT

spec = importlib.util.spec_from_file_location("replay_app", ROOT / "app" / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def lead(t_h: float, arm: str, entity: str) -> dict:
    ranked = [{"rank": 1, "entity_id": entity, "p_real": 0.9, "wafers_at_risk": 50.0}]
    data = {"ranked": ranked}
    return {
        "t_h": t_h,
        "arm": arm,
        "source": "orchestrator",
        "kind": "leads",
        "data": data,
    }


def saving(saved: bool) -> dict:
    return {"saved": {"low": 1000.0, "high": 2000.0}} if saved else {"reference": True}


@pytest.fixture
def run_folder(tmp_path):
    score = {
        arm: {
            "detected": [found],
            "wafers": [w],
            "lost_t_h": [float(t) for t in range(10, 10 + w)],
            "wrong_inspections": 1,
            "false_leads": 2,
            "saving": saving(found),
        }
        for arm, found, w in (("status_quo", False, 40), ("spc", True, 5))
    }
    meta = {"run_id": "abc", "arms": ["status_quo", "spc"], "days": 2}
    meta |= {"count_from_h": None, "horizon_h": 48.0, "scenario": "s", "seed": 1}
    events = [lead(5.0, "spc", "C1"), lead(20.0, "spc", "C3"), lead(30.0, "x", "C9")]
    doc = {"meta": meta, "events": events, "score": score}
    (tmp_path / "abc").mkdir()
    (tmp_path / "abc" / "explorer_run.json").write_text(json.dumps(doc))
    return tmp_path


def test_app_views_follow_the_clock(run_folder):
    runs = app.find_runs(run_folder)
    assert list(runs) == ["abc (status_quo, spc, 2 d)"]
    doc = json.loads(next(iter(runs.values())).read_text())
    assert app.leads_at(doc, "spc", 10.0)["entity_id"].tolist() == ["C1"]
    assert app.leads_at(doc, "spc", 40.0)["entity_id"].tolist() == ["C3"]
    assert app.leads_at(doc, "spc", 1.0).empty
    assert app.events_until(doc, "spc", 25.0)["t_h"].tolist() == [20.0, 5.0]
    curve = app.lost_curve(doc, 30.0)
    assert curve.groupby("method")["wafers"].max().to_dict() == {
        "spc": 5,
        "status_quo": 21,  # lost at 10, 11, ..., 30 h
    }
    table = app.counts(doc).set_index("method")
    assert table.loc["spc", "faults found"] == "1/1"
    assert table.loc["status_quo", "$ saved"] == "reference"


def test_load_run_with_events_out_of_time_order_gives_the_time_ordered_views(tmp_path):
    note = {"t_h": 25.0, "arm": "spc", "source": "spc", "kind": "alarm", "data": {}}
    events = [lead(5.0, "spc", "C1"), note, lead(20.0, "spc", "C3")]
    events.append(lead(20.0, "spc", "C4"))  # the same hour: the later in the file
    (tmp_path / "run.json").write_text(json.dumps({"meta": {}, "events": events}))
    doc = app.load_run(tmp_path / "run.json")  # explorer_run/2: not in time order
    assert app.leads_at(doc, "spc", 22.0)["entity_id"].tolist() == ["C4"]
    assert app.events_until(doc, "spc", 30.0)["t_h"].tolist() == [25.0, 20.0, 20.0, 5.0]


def test_build_clock_views_run_on_the_users_changes_only(run_folder):
    demo = app.build(run_folder)  # on "change", a run's load called them out of range
    on = {
        d["api_name"]: [e for _, e in d["targets"]] for d in demo.config["dependencies"]
    }
    assert on["on_clock"] == on["on_clock_1"] == ["input"]


def test_build_wafers_lost_chart_titles_its_legend_method(run_folder):
    demo = app.build(run_folder)  # not "arm": readers don't say it
    plot = next(c for c in demo.config["components"] if c["type"] == "nativeplot")
    assert plot["props"]["color"] == "method"  # the legend's title: a curve column


def test_app_builds_without_launching(run_folder):
    demo = app.build(run_folder)
    assert type(demo).__name__ == "Blocks"
    assert demo.analytics_enabled is False  # the app sends nothing anywhere
    assert os.environ["GRADIO_ANALYTICS_ENABLED"] == "False"
