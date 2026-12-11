"""Each arm's cost basis of finished jobs, which score.json leaves out, so a page can
price arms read together with ``money.saving()``.

Only the scorer's loading (``rescore.load_job``) reads ``<arm>/sealed/``. The output
holds the fault keys and each arm's basis (inspections, wrongly held wafers), nothing
else from there. Check: ``money.saving()`` on each written basis gives exactly the
saving stored in the job's score.json.

Usage: PYTHONPATH=src python scripts/cost_basis.py results/runs/<job id> ...
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from rescore import load_job

from ai_semi.config import RESULTS_DIR, code_version
from ai_semi.scoring.money import saving
from ai_semi.scoring.score import keyed_faults, score_arm


def bases(folder: Path) -> dict:
    """Fault keys (score_job's order) and each arm's cost basis."""
    cfg, events, arms = load_job(folder)
    reference = cfg["run"]["job"]["reference"]
    ref = reference if reference in arms else next(iter(arms))
    keyed = {arm: keyed_faults(truth["events"]) for arm, (truth, _) in arms.items()}
    keys = list(keyed[ref])
    for arm in arms:
        keys += [key for key in keyed[arm] if key not in keys]
    basis = {
        arm: score_arm([e for e in events if e["arm"] == arm], truth, wafers, keys)[
            "_basis"
        ]
        for arm, (truth, wafers) in arms.items()
    }
    return {"keys": [list(key) for key in keys], "basis": basis}


def check(folder: Path, written: dict) -> dict[str, bool]:
    """Per arm: money.saving() on the written basis equals score.json's saving."""
    cfg = json.loads((folder / "provenance.json").read_text())["config"]
    reference, table = cfg["run"]["job"]["reference"], cfg["costs"]
    stored = json.loads((folder / "score.json").read_text())["score"]
    keys = [tuple(key) for key in written["keys"]]
    scores = {arm: s | {"_basis": written["basis"][arm]} for arm, s in stored.items()}
    out = {}
    for arm, score in scores.items():
        got, _ = saving(score, scores.get(reference), table, arm == reference, keys)
        out[arm] = got == score["saving"]
        print(f"  {arm:13s} equal={out[arm]}  stored {score['saving'].get('saved')}")
        print(f"  {'':13s}             recomputed {got.get('saved')}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folders", nargs="+", type=Path, help="finished job folders")
    args = parser.parse_args()
    stamp, code = datetime.now(UTC).strftime("%Y%m%d-%H%M%S"), code_version()
    out = RESULTS_DIR / "cost_basis" / f"{stamp}_{code}"
    out.mkdir(parents=True)
    checked = {}
    for folder in args.folders:
        path = out / f"{folder.name}.json"
        with path.open("x") as handle:
            json.dump(bases(folder), handle, indent=1, allow_nan=False)
        print(folder.name)  # checked on the file as written, as the page will read it
        checked[folder.name] = check(folder, json.loads(path.read_text()))
    provenance = {"code_version": code, "started_utc": stamp, "script": __file__}
    provenance |= {"inputs": [str(f.resolve()) for f in args.folders]}
    provenance |= {"saving_matches_score_json": checked}
    with (out / "provenance.json").open("x") as handle:
        json.dump(provenance, handle, indent=1)
    (out.parent / "LATEST.txt").write_text(out.name + "\n")
    print(out)


if __name__ == "__main__":
    main()
