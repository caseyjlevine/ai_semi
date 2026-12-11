"""Rerun the code an arm's agents ran, on its kept inputs.

    PYTHONPATH=src .venv/bin/python scripts/rerun_agent_code.py <run folder> \
        [--arm agents] [--call ID | --since ID] [--gpu]

The run folder is a job's (``runs/<job id>``); it may still be running. Each rerun
writes ``reruns/<YYYYMMDD-HHMMSS>_<job id>_<arm>/report.json`` under the results root
and prints the counts and each mismatch, grouped by kind. ``--gpu`` refits GPU fits on
a Colab runtime that is already up (it never starts one); by default they run on the
VM's CPU. A report on a run already moved to the shared folder moves there too.
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from ai_semi.agents.rerun import rerun
from ai_semi.config import RESULTS_DIR
from ai_semi.moves import SHARED, publish


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--arm", default="agents")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--call")
    which.add_argument("--since")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    acfg = json.loads((args.run / "provenance.json").read_text())["config"]["agents"]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / "reruns" / f"{stamp}_{args.run.name}_{args.arm}"
    out.mkdir(parents=True)
    report = rerun(args.run / args.arm, out, acfg, args.call, args.since, args.gpu)
    latest = out.parent / f".LATEST.{os.getpid()}"
    latest.write_text(out.name + "\n")
    os.replace(latest, out.parent / "LATEST.txt")
    print(f"kept {report['kept']}, rerun {report['rerun']}, matched", end=" ")
    print(f"{len(report['matched'])}; fits on the {report['fits_on']}; {out}")
    for kind, calls in report["mismatched"].items():
        print(f"{kind}: {len(calls)}")
        for entry in calls:
            print(f"  {entry['call']} ({entry['kind']}): {entry['why']}")
    if not (RESULTS_DIR / "runs" / args.run.name).exists():  # it moved
        aside = RESULTS_DIR / "moved_to_shared" / "reruns" / out.name
        print(f"moved: {publish(out, SHARED / 'reruns' / out.name, aside)}")


if __name__ == "__main__":
    main()
