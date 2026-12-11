"""Re-score finished jobs from their event logs and truth with the current scorer.

The run folders are only read. Each pass writes a new folder,
``results/rescore_h1/<UTC stamp>_<code version>/``, with the new scores, a before/after
table per fault and per arm, and its provenance.

Usage: PYTHONPATH=src python scripts/rescore.py results/runs/<job id> ...
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ai_semi.config import RESULTS_DIR, code_version
from ai_semi.context import EventLog
from ai_semi.scoring.score import score_job


def load_job(folder: Path) -> tuple[dict, list[dict], dict]:
    """A finished job's config, events and arms (truth, wafers), as ``Job.run`` scores
    them: the only reader of ``<arm>/sealed/`` in these scripts."""
    provenance = json.loads((folder / "provenance.json").read_text())
    cfg, begin = provenance["config"], provenance["count_from_h"]
    arms = {}
    for arm in cfg["run"]["job"]["arms"]:
        truth = json.loads((folder / arm / "sealed" / "truth.json").read_text())
        if begin is not None:  # a continued job scores only the faults that began in it
            truth["events"] = [f for f in truth["events"] if f["onset_h"] >= begin]
        wafers = pd.read_parquet(folder / arm / "sealed" / "wafers.parquet")
        arms[arm] = (truth, wafers)
    return cfg, EventLog.read(folder / "events.jsonl"), arms


def rescore(folder: Path) -> dict:
    """The job's result as the current scorer computes it (as ``Job.run`` scores)."""
    cfg, events, arms = load_job(folder)
    return score_job(events, arms, cfg["costs"], cfg["run"]["job"]["reference"])


def compare(before: dict, after: dict) -> list[dict]:
    """One row per arm and fault: wafers, found, and the arm's saving (low, $)."""
    rows = []
    for arm, new in after["score"].items():
        old = before["score"][arm]
        for i, fault in enumerate(after["truth"]["faults"]):
            win = new["windows"][i] or fault | {"entity_ids": [fault["entity_id"]]}
            rows.append(  # the arm's own onset: a repair moves a segment's later faults
                {
                    "arm": arm,
                    "fault": f"{win['entity_ids'][0]} @ {win['onset_h']:.1f} h",
                    "wafers_before": old["wafers"][i],
                    "wafers_after": new["wafers"][i],
                    "found_before": old["detected"][i],
                    "found_after": new["detected"][i],
                    "stop_h_after": (new["windows"][i] or {}).get("stop_h"),
                }
            )
        saved = (old["saving"].get("saved"), new["saving"].get("saved"))
        rows.append(
            {"arm": arm, "fault": "saved_usd", "before": saved[0]} | {"after": saved[1]}
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folders", nargs="+", type=Path, help="finished job folders")
    args = parser.parse_args()
    stamp, code = datetime.now(UTC).strftime("%Y%m%d-%H%M%S"), code_version()
    out = RESULTS_DIR / "rescore_h1" / f"{stamp}_{code}"
    out.mkdir(parents=True)
    table = {}
    for folder in args.folders:
        before = json.loads((folder / "score.json").read_text())
        after = rescore(folder)
        with (out / f"{folder.name}_score.json").open("x") as handle:
            json.dump(after, handle, allow_nan=False)
        table[folder.name] = compare(before, after)
    with (out / "before_after.json").open("x") as handle:
        json.dump(table, handle, indent=1, allow_nan=False)
    provenance = {"code_version": code, "started_utc": stamp}
    provenance |= {"inputs": [str(f.resolve()) for f in args.folders]}
    with (out / "provenance.json").open("x") as handle:
        json.dump(provenance, handle, indent=1)
    (out.parent / "LATEST.txt").write_text(out.name + "\n")
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
