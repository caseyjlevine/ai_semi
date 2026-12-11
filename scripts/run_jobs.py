"""Run job files: ``run_jobs.py jobs/*.toml --workers 2 --shard 1/3``.

Each job file holds config overrides by file name, e.g. ``[run.job]`` ``seed = 5001``.

A stopped attempt of a job goes to the shared archive when the job starts
again. A finished run moves to the shared folder and joins the explorer. This process's
own log stays until it exits; ``--move <job id>`` then moves it. Exit 4: every job
finished but a move failed (the reason is printed). A job that fails exits 1.

Each arm saves itself every fab day. ``--stop <job id>`` (or SIGTERM
to this process) stops a running job after each arm's next save; exit 5: a job stopped.
A new job file with ``continue_from = "<that id>"`` resumes it, on new code if need be.
"""

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path

from ai_semi import saves
from ai_semi.config import RESULTS_DIR, ROOT
from ai_semi.job import Job
from ai_semi.moves import SHARED, finished, run_and_move, stopped


def add_to_explorer(job_id: str) -> None:
    """Run ``viz_explorer.py --add``: the run joins the newest page."""
    script = ROOT / "scripts" / "viz_explorer.py"
    subprocess.run([sys.executable, str(script), "--add", job_id], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="job files (TOML)")
    parser.add_argument("--workers", type=int, default=1, help="jobs at a time")
    parser.add_argument("--shard", default="1/1", help="k/n: every n-th file from k")
    parser.add_argument("--ids", action="store_true", help="print job ids; run none")
    parser.add_argument("--move", metavar="ID", help="move a finished run, or its log")
    parser.add_argument("--archive", metavar="ID", help="archive a run that stopped")
    parser.add_argument("--stop", metavar="ID", help="stop a running job at its saves")
    args = parser.parse_args()
    if args.ids:  # the id hashes the resolved config and the code version
        for path in args.files:
            print(f"{path}: {Job(tomllib.loads(path.read_text())).job_id}")
        return
    if args.move:  # what is still on the VM: the folder, its logs, rerun reports
        moved = finished(args.move, RESULTS_DIR, SHARED)
        print(*moved, sep="\n")
        if SHARED / "runs" / args.move in moved:
            add_to_explorer(args.move)
        return
    if args.stop:  # each arm stops after its next day save
        folder = RESULTS_DIR / "runs" / args.stop
        if not folder.is_dir():
            sys.exit(f"no run folder {folder}")
        (folder / saves.STOP).touch()
        print(f"asked {args.stop} to stop at each arm's next day save")
        return
    if args.archive:  # abandon a run whose process has exited
        print(stopped(args.archive, RESULTS_DIR, SHARED))
        return
    say = lambda text: print(text, flush=True)  # noqa: E731
    ids, code = run_and_move(args.files, args.workers, args.shard, add=add_to_explorer,
                             say=say)  # fmt: skip
    for path, job_id in ids.items():
        print(f"{path}: {job_id}")
    sys.exit(code)


if __name__ == "__main__":
    main()
