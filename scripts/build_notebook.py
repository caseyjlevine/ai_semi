"""Write and execute ``notebooks/walkthrough.ipynb``: the project in the six
CRISP-DM phases, read from the run files under ``lfs/runs/``
(``configs/notebook.toml``), ending with the replay demo. Nobody edits the notebook
by hand; change this script.

The notebook reads only the repo: the run files, ``notebooks/datasets.csv`` and
``app/app.py``. It makes no LLM call and needs no ``results/`` folder or sealed file
(``scripts/prepare_notebook_runs.py`` made the run files, once).

Usage: python scripts/build_notebook.py [--no-execute]
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "walkthrough.ipynb"
TIMEOUT_S = 900
CLOSE_DEMO = "NOTEBOOK_CLOSE_DEMO"  # tells the demo cell to stop the demo it started

INTRO = """# Finding the Fault: Error-Controlled Agent

A walk through the project in the six CRISP-DM phases. Every table and plot below is
read from the recorded runs in `lfs/runs/` when the notebook runs; no number is typed
in, and nothing calls an LLM. Each run is a simulated fab with faults planted blind,
scored after the run against the sealed plan. The last section starts the replay demo
on the same files."""

SETUP = """import importlib.util
import json
import os
import tomllib
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CONFIG = tomllib.loads(
    (ROOT / os.environ.get("NOTEBOOK_RUNS", "configs/notebook.toml")).read_text()
)
spec = importlib.util.spec_from_file_location("app", ROOT / "app" / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)
FOLDER = ROOT / CONFIG["folder"]
RUNS = {
    job: json.loads((FOLDER / job / "explorer_run.json").read_text())
    for job in CONFIG["runs"]
}
LABELS = {job: entry["label"] for job, entry in CONFIG["runs"].items()}
SETTINGS = {  # each run's settings, from its provenance
    job: {(g["id"], f["key"]): f["value"] for g in doc["inputs"] for f in g["fields"]}
    for job, doc in RUNS.items()
}
RULES = {
    job: "no human baseline"
    if "human" not in doc["meta"]["arms"]
    else "rule 2: an engineer per tool, one alarm at a time"
    if SETTINGS[job].get(("methods", "human.one_at_a_time"))
    else "rule 1: an engineer per machine, every alarm"
    for job, doc in RUNS.items()
}
EXAMPLE, LABEL = RUNS[CONFIG["example"]], LABELS[CONFIG["example"]]
pd.set_option("display.max_colwidth", 90)
print(f"{len(RUNS)} runs read from {CONFIG['folder']}; the example is {LABEL}")"""

BUSINESS = """## 1 Business understanding

When an etch chamber drifts or a part goes bad, a fab usually learns at wafer sort, days
after the wafers ran. The decision here is where an engineer looks first: which tool,
chamber or time window. The system does not diagnose; it ranks leads and the engineer
interprets them. Success is the wafers run through a faulty machine before the first
inspection request on it, against waiting for sort, with false leads and wrong
inspections counted against it. The table shows what waiting for sort costs in each
run, and the rule its human baseline worked under (section 4)."""

BUSINESS_CODE = """pd.DataFrame(
    {
        "run": LABELS[job],
        "days": doc["meta"]["days"],
        "human baseline": RULES[job],
        "faults planted": len(doc["truth"]["faults"]),
        "wafers through a faulty machine, waiting for sort": sum(
            w or 0 for w in doc["score"]["status_quo"]["wafers"]
        ),
    }
    for job, doc in RUNS.items()
)"""

DATA = """## 2 Data understanding

No public dataset holds a fab's history with known faults, so the faults are planted in
a simulated fab built from course and public datasets. Each source fills one part of the
fab, and each value is released only when it would be known: a wafer's sort result
comes days after its etch. The real sources set noise and shapes; long-term drift is
assumed, not swept."""

DATA_CODE = """pd.read_csv(ROOT / "notebooks" / "datasets.csv")"""

PREP = """## 3 Data preparation

Rows reach every method in time order, hour by hour: a method sees only rows already
known, and its claims are judged on the windows that follow. Splits are by lot or
chamber, never by wafer. The plot shows the example run's rows released per day by
source, with the planted faults' windows shaded (as they ran when waiting for sort),
and the table lists those faults."""

PREP_CODE = """steps = [
    {"day": int(e["t_h"] // 24)} | e["data"]["rows"]
    for e in EXAMPLE["events"]
    if e["kind"] == "step" and e["arm"] == "status_quo"
]
released = pd.DataFrame(steps).groupby("day").sum()
end_h = EXAMPLE["meta"]["horizon_h"]
fig, ax = plt.subplots(figsize=(9, 3.5))
released.plot(ax=ax, logy=True, linewidth=1)
for fault in EXAMPLE["truth"]["faults"]:
    span = fault["onset_h"] / 24, (fault["end_h"] or end_h) / 24
    ax.axvspan(*span, color="red", alpha=0.15)
ax.set(xlabel="fab day", ylabel="rows released per day")
ax.set_title(f"{LABEL}: shaded, a planted fault")
ax.legend(ncol=4, fontsize=8)
plt.show()
faults = pd.DataFrame(EXAMPLE["truth"]["faults"])
faults[["type", "entity_id", "onset_h", "end_h", "sort_h"]]"""

MODEL = """## 4 Modeling

Up to three methods run on the same fab and seed (the batch fabs run the first two).
`status_quo` waits for sort. `human` runs
SPC charts, a fixed screening script and commonality analysis, with engineers who act on
its alarms: under rule 1 each machine's engineer takes every alarm at once; under rule 2
a tool's one engineer works one alarm or data stream at a time (section 1 gives each
run's rule, read from its settings). `agents` is a team of LLM agents (search, test,
critic) that write code, train models and make claims. Every claim goes through the
same checker: each new window gives a z against the machine's own past and its peers,
the evidence builds up as an e-value, and the claim is accepted once it passes the bar,
or rejected. The table follows, window by window, the claim behind the example run's
first correct catch: the first claim accepted on the machine of the first planted
fault. The line under it is the run's longest decided claim."""

MODEL_CODE = """events = [e for e in EXAMPLE["events"] if e["arm"] == "agents"]
checks = pd.DataFrame(e["data"] for e in events if e["kind"] == "check")
claims = {e["data"]["claim_id"]: e["data"] for e in events if e["kind"] == "claim"}
fault = min(EXAMPLE["truth"]["faults"], key=lambda f: f["onset_h"])
on_it = [c for c, claim in claims.items() if claim["entity_id"] == fault["entity_id"]]
accepted = checks[(checks["decision"] == "accept") & checks["claim_id"].isin(on_it)]
chosen = accepted["claim_id"].iloc[0]  # checks are in time order
claim = claims[chosen]
print(f"claim {chosen} by {claim['role']} on {claim['entity_id']} ({fault['type']}):")
print(claim["words"][:300])
columns = ["window_start_h", "window_end_h", "n", "z", "e", "e_value"]
columns += ["threshold", "decision"]
display(checks[checks["claim_id"] == chosen][columns].round(2))
decided = checks[checks["decision"] != "open"]["claim_id"]
windows = checks[checks["claim_id"].isin(decided)].groupby("claim_id").size()
longest = windows.idxmax()
last = checks[checks["claim_id"] == longest]["decision"].iloc[-1]
n, words = windows[longest], claims[longest]["words"][:150]
print(f"The longest decided claim took {n} windows, {last}ed: {words}")"""

EVAL = """## 5 Evaluation

A lead counts as correct when it points to where a planted fault is; the scorer reads
the sealed plan only after the run. The first table gives each run's counts per method:
faults found, wafers lost before the first inspection request on the faulty machine,
wrong inspections, false leads and the dollars saved against waiting for sort, low to
high (wet-clean downtime not priced). The plot shows how the example run's wafers
lost grow over
the fab clock, method by method."""

EVAL_CODE = """\
table = pd.concat(app.counts(doc).assign(run=LABELS[job]) for job, doc in RUNS.items())
display(table.set_index(["run", "method"]))
curve = app.lost_curve(EXAMPLE, EXAMPLE["meta"]["horizon_h"])
fig, ax = plt.subplots(figsize=(9, 3.5))
for method, part in curve.groupby("method"):
    ax.step(part["t_h"] / 24, part["wafers"], where="post", label=method)
ax.set(xlabel="fab day", ylabel="wafers lost so far", title=LABEL)
ax.legend()
plt.show()"""

DEPLOY = """## 6 Deployment

The same run files drive the replay demo, `app/app.py`. It replays a recorded run with
no LLM calls: pick a run and a method, then
move the clock to see the lead list, the latest events and the wafers lost so far. The
cell below starts it at the address it prints, and it runs until the kernel stops
(`python app/app.py lfs/runs` starts it on its own). The build that saved these outputs
stops it again at once."""

DEPLOY_CODE = """demo = app.build(FOLDER)
demo.launch(prevent_thread_lock=True, server_name="127.0.0.1", quiet=True, inline=False)
print("The demo started at", demo.local_url)
if os.environ.get("NOTEBOOK_CLOSE_DEMO"):  # set by scripts/build_notebook.py only
    demo.close()
    print("and has stopped (a build).")"""

CELLS = [
    ("markdown", INTRO),
    ("code", SETUP),
    ("markdown", BUSINESS),
    ("code", BUSINESS_CODE),
    ("markdown", DATA),
    ("code", DATA_CODE),
    ("markdown", PREP),
    ("code", PREP_CODE),
    ("markdown", MODEL),
    ("code", MODEL_CODE),
    ("markdown", EVAL),
    ("code", EVAL_CODE),
    ("markdown", DEPLOY),
    ("code", DEPLOY_CODE),
]


def notebook() -> nbformat.NotebookNode:
    """The walkthrough's cells, unexecuted."""
    make = {
        "markdown": nbformat.v4.new_markdown_cell,
        "code": nbformat.v4.new_code_cell,
    }
    book = nbformat.v4.new_notebook(cells=[make[kind](text) for kind, text in CELLS])
    book.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    return book


def execute(book: nbformat.NotebookNode, where: Path) -> nbformat.NotebookNode:
    """``book`` run top to bottom in ``where`` (raises on an error cell). The kernel
    inherits ``CLOSE_DEMO``, so the demo cell stops its demo: nothing keeps running."""
    runner = ExecutePreprocessor(timeout=TIMEOUT_S, kernel_name="python3")
    before = os.environ.get(CLOSE_DEMO)
    os.environ[CLOSE_DEMO] = "1"
    try:
        runner.preprocess(book, {"metadata": {"path": str(where)}})
    finally:
        if before is None:
            del os.environ[CLOSE_DEMO]
        else:
            os.environ[CLOSE_DEMO] = before
    return book


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-execute", action="store_true", help="write cells only")
    args = parser.parse_args()
    book, start = notebook(), time.monotonic()
    if not args.no_execute:
        execute(book, NOTEBOOK.parent)
    NOTEBOOK.parent.mkdir(exist_ok=True)
    nbformat.write(book, NOTEBOOK)
    took = time.monotonic() - start
    print(f"wrote {NOTEBOOK.relative_to(ROOT)} ({took:.0f} s)")


if __name__ == "__main__":
    main()
