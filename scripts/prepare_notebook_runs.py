"""Make the run files the notebook and the demo ship with. A separate
step, run once by hand where the finished runs are; building the notebook never runs
it.

For each run in ``configs/notebook.toml``: score it with today's scorer
(``scripts/rescore.py``, which reads the run's sealed truth), stop unless that equals
its reference rescore, stage the explorer export's four inputs in ``staging/<id>/``
(links to the run's provenance, event log and rows, and the fresh score), write the
export there and copy it to ``lfs/runs/<id>/explorer_run.json``, the venv's path made
relative as the export makes the repo's. Run folders are only read.
At the end the staging folder is moved into ``trash``.

Usage: PYTHONPATH=src python scripts/prepare_notebook_runs.py REFERENCE STAGING TRASH
    REFERENCE: a rescore folder holding ``<id>_score.json`` for every listed run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_semi.config import ROOT, find
from ai_semi.explorer import ExplorerExport

READ = ("provenance.json", "events.jsonl", "rows.jsonl.gz")  # with score.json: all four
VENV = f"{Path(sys.prefix)}/"  # agent errors' tracebacks name its files; the export
# strips only the repo's root, so this is stripped the same way (test_config)


def first_difference(a: Any, b: Any, path: str = "") -> str | None:
    """The first key path where ``a`` and ``b`` differ, or None if they are equal."""
    if type(a) is not type(b):
        return path or "/"
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return f"{path}/{{keys}}"
        found = (first_difference(a[k], b[k], f"{path}/{k}") for k in a)
        return next((p for p in found if p is not None), None)
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}/[len]"
        found = (
            first_difference(x, y, f"{path}/{i}")
            for i, (x, y) in enumerate(zip(a, b, strict=True))
        )
        return next((p for p in found if p is not None), None)
    return None if a == b else path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("reference", "staging", "trash"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cfg = tomllib.loads((ROOT / "configs" / "notebook.toml").read_text())
    spec = importlib.util.spec_from_file_location(
        "rescore", ROOT / "scripts" / "rescore.py"
    )
    rescore = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rescore)
    for job in cfg["runs"]:
        folder = find(f"runs/{job}")
        fresh = json.loads(json.dumps(rescore.rescore(folder), allow_nan=False))
        reference = json.loads((args.reference / f"{job}_score.json").read_text())
        where = first_difference(fresh, reference)
        if where is not None:
            raise SystemExit(
                f"{job}: today's score differs from its reference at {where}"
            )
        stage = args.staging / job
        stage.mkdir(parents=True)
        for name in READ:
            (stage / name).symlink_to(folder / name)
        with (stage / "score.json").open("x") as handle:
            json.dump(fresh, handle, allow_nan=False)
        made = ExplorerExport().write(stage)
        target = ROOT / cfg["folder"] / job / "explorer_run.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        text = made.read_text()
        with target.open("x") as handle:
            handle.write(text.replace(VENV, ""))
        size_mb, cut = target.stat().st_size / 1e6, text.count(VENV)
        print(f"{job}: score equals {args.reference.name}'s; {size_mb:.1f} MB written")
        print(f"  {cut} venv paths made relative")
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    shutil.move(str(args.staging), str(args.trash / f"notebook_staging_{stamp}"))


if __name__ == "__main__":
    main()
