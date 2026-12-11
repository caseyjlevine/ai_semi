"""The demo: replay a recorded run from its explorer run file (no LLM calls).

    python app/app.py [runs folder]   # default: results/runs; each job's
                                      # explorer_run.json is one choice

Pick a run and a method, then move the clock: the lead list, the latest events and the
wafers each method lost so far follow it. The counts table holds the scorer's result.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

os.environ.setdefault(
    "GRADIO_ANALYTICS_ENABLED", "False"
)  # before gradio: send nothing
RUNS = Path(__file__).resolve().parents[1] / "results" / "runs"
SHOWN_EVENTS = 40


def find_runs(folder: Path) -> dict[str, Path]:
    """Run files under ``folder`` by a label: ``<run_id> (<arms>, <days> d)``."""
    out = {}
    for path in sorted(Path(folder).glob("*/explorer_run.json")):
        meta = json.loads(path.read_text())["meta"]
        out[f"{meta['run_id']} ({', '.join(meta['arms'])}, {meta['days']} d)"] = path
    return out


def load_run(path: Path) -> dict[str, Any]:
    """A run file, its events in time order: an explorer_run/2 file's are not, and the
    views stop at the first event after the clock. The sort is stable, so an hour's
    events keep their order."""
    doc = json.loads(Path(path).read_text())
    doc["events"] = sorted(doc.get("events", []), key=lambda e: e["t_h"])
    return doc


def leads_at(doc: dict[str, Any], arm: str, t_h: float) -> pd.DataFrame:
    """The arm's lead list as it stood at ``t_h``."""
    ranked = []
    for e in doc["events"]:
        if e["t_h"] > t_h:
            break
        if e["arm"] == arm and e["kind"] == "leads":
            ranked = e["data"]["ranked"]
    columns = ["rank", "entity_id", "p_real", "wafers_at_risk", "hold"]
    return pd.DataFrame(
        [{c: r.get(c) for c in columns} for r in ranked], columns=columns
    )


def events_until(doc: dict[str, Any], arm: str, t_h: float) -> pd.DataFrame:
    """The arm's latest events up to ``t_h`` (steps left out), newest first; times in h,
    to 0.1 h."""
    rows = [
        {"t_h": round(e["t_h"], 1), "source": e["source"], "kind": e["kind"]}
        | {"data": json.dumps(e["data"])[:200]}
        for e in doc["events"]
        if e["arm"] == arm and e["t_h"] <= t_h and e["kind"] != "step"
    ]
    return pd.DataFrame(
        rows[-SHOWN_EVENTS:][::-1], columns=["t_h", "source", "kind", "data"]
    )


def lost_curve(doc: dict[str, Any], t_h: float) -> pd.DataFrame:
    """Cumulative wafers through faulty machines before a correct lead, per method."""
    rows = []
    for arm, score in doc.get("score", {}).items():
        times = [t for t in score["lost_t_h"] if t <= t_h]
        rows.append(
            {"t_h": doc["meta"]["count_from_h"] or 0.0, "method": arm, "wafers": 0}
        )
        rows += [
            {"t_h": t, "method": arm, "wafers": i + 1} for i, t in enumerate(times)
        ]
        rows.append({"t_h": t_h, "method": arm, "wafers": len(times)})
    return pd.DataFrame(rows, columns=["t_h", "method", "wafers"])


def counts(doc: dict[str, Any]) -> pd.DataFrame:
    """The scorer's result per method (absent for a real fab: an empty table)."""
    rows = []
    for arm, score in doc.get("score", {}).items():
        saved = score["saving"].get("saved")
        rows.append(
            {
                "method": arm,
                "faults found": f"{sum(map(bool, score['detected']))}"
                f"/{len(score['detected'])}",
                "wafers lost": sum(w or 0 for w in score["wafers"]),
                "wrong inspections": score["wrong_inspections"],
                "false leads": score["false_leads"],
                "$ saved": f"{saved['low']:,.0f} to {saved['high']:,.0f}"
                if saved
                else "reference"
                if score["saving"].get("reference")
                else "-",
            }
        )
    return pd.DataFrame(rows)


def build(folder: Path = RUNS):
    """The Gradio app over the run files in ``folder``."""
    import gradio as gr

    runs = find_runs(folder)
    blocks = gr.Blocks(title="Finding the Fault: replay", analytics_enabled=False)
    with blocks as demo:
        gr.Markdown("# Finding the Fault: replay of a recorded run")
        with gr.Row():
            pick = gr.Dropdown(list(runs), label="Run", value=next(iter(runs), None))
            arm = gr.Dropdown([], label="Method")
        clock = gr.Slider(0, 1, value=0, step=1, label="Fab clock (h)")
        facts = gr.Markdown()
        table = gr.Dataframe(label="Counts (scored against the planted faults)")
        curve = gr.LinePlot(x="t_h", y="wafers", color="method", label="Wafers lost")
        leads = gr.Dataframe(label="Lead list at this hour")
        log = gr.Dataframe(label="Latest events")
        state = gr.State({})

        def on_run(label):
            doc = load_run(runs[label]) if label else {"meta": {}}
            meta = doc["meta"]
            start = meta.get("count_from_h") or 0.0
            end = meta.get("horizon_h", 1.0)
            text = ", ".join(
                f"{k} {meta.get(k)}" for k in ("scenario", "seed", "model")
            )
            arms = meta.get("arms", [])
            name = arms[-1] if arms else None
            return (
                doc,
                gr.Dropdown(arms, value=name),
                gr.Slider(start, end, value=end),
                text,
                counts(doc) if label else None,
                *on_clock(doc, name, end),
            )

        def on_clock(doc, name, t_h):
            if not doc.get("events") or name is None:
                return None, None, None
            return (
                lost_curve(doc, t_h),
                leads_at(doc, name, t_h),
                events_until(doc, name, t_h),
            )

        shown = [state, arm, clock, facts, table, curve, leads, log]
        pick.change(on_run, pick, shown)
        # The user's changes only: on_run's own updates came with the old clock value.
        for part in (arm, clock):
            part.input(on_clock, [state, arm, clock], [curve, leads, log])
        demo.load(on_run, pick, shown)
    return demo


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else RUNS).launch()
