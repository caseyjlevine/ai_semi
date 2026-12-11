"""Finished runs move to the shared folder.

A run writes to the VM's disk while it runs, because the share is slow. When
it finishes, its folder, logs and rerun reports are copied to the shared results root
(files and their times only: the share refuses owners and groups), checked byte for
byte, published under their own name in one rename, and the VM copy is set aside. A run
that stopped goes to the shared archive instead. Nothing is overwritten or deleted.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import shutil
import sys
import tomllib
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

from ai_semi import saves
from ai_semi.config import EARLIER_RESULTS, RESULTS_DIR, load
from ai_semi.job import Job, run_files, shard_files

log = logging.getLogger(__name__)
SHARED = EARLIER_RESULTS[0] if EARLIER_RESULTS else None  # the clone's results/
MOVE_FAILED = 4  # every job finished, a move didn't (the launch chain's 3: wrong id)
STOPPED = 5  # a job stopped at a day save: resume it, don't chain on
CHUNK = 1 << 20
TAIL_BYTES = 1 << 16  # enough of events.jsonl for its last whole line
_PARTS = itertools.count()


class MoveError(RuntimeError):
    """A copy that failed or didn't match; the VM copy is where it was."""


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S")


def _copy_file(source: Path, target: Path) -> None:
    if source.is_symlink():
        raise MoveError(f"{source} is a link; links aren't moved")
    shutil.copyfile(source, target)
    info = source.stat()
    os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))


def _copy(source: Path, target: Path) -> None:
    """``source`` (a file or folder) to the new ``target``: files and times only."""
    if source.is_file():
        return _copy_file(source, target)
    folders = []
    for here, dirs, files in os.walk(source):
        rel = Path(here).relative_to(source)
        (target / rel).mkdir()
        folders.append(rel)
        for name in [*files, *(d for d in dirs if Path(here, d).is_symlink())]:
            _copy_file(Path(here, name), target / rel / name)
    for rel in folders:  # after their contents, which change a folder's time
        info = (source / rel).stat()
        os.utime(target / rel, ns=(info.st_atime_ns, info.st_mtime_ns))


def _listing(root: Path) -> dict[Path, bool]:
    """Every path under ``root`` -> whether it is a folder (a file: {".": False})."""
    if root.is_file():
        return {Path("."): False}
    out = {}
    for here, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(here, name)
            out[path.relative_to(root)] = path.is_dir()
    return out


def _same_bytes(a: Path, b: Path) -> bool:
    if a.stat().st_size != b.stat().st_size:
        return False
    with a.open("rb") as one, b.open("rb") as two:
        while chunk := one.read(CHUNK):
            if chunk != two.read(len(chunk)):
                return False
    return True


def _check(source: Path, copy: Path) -> None:
    """Raise :class:`MoveError` unless ``copy`` holds the same paths and bytes."""
    mine, theirs = _listing(source), _listing(copy)
    if mine != theirs:
        odd = sorted(map(str, set(mine).symmetric_difference(theirs)))[:5]
        raise MoveError(f"the copy's files differ from the VM's: {odd}")
    for rel, folder in mine.items():
        if not folder and not _same_bytes(source / rel, copy / rel):
            raise MoveError(f"{rel} differs from the VM's copy")


def _room(source: Path, share: Path) -> None:
    """Raise :class:`MoveError` if copying ``source`` would leave ``share`` with less
    free space than ``configs/moves.toml``'s floor."""
    size = sum(
        (Path(here) / name).stat().st_size
        for here, _, files in os.walk(source)
        for name in files
    ) if source.is_dir() else source.stat().st_size  # fmt: skip
    floor_gb = float(load("moves")["min_free_gb"])
    left = shutil.disk_usage(share).free - size
    if left < floor_gb * 1e9:
        raise MoveError(
            f"{source}: copying {size / 1e9:.1f} GB would leave {left / 1e9:.1f} GB "
            f"free in {share}, under its {floor_gb:g} GB floor; nothing was copied, "
            "the VM copy is in place"
        )


def publish(source: Path, target: Path, aside: Path) -> Path:
    """Copy ``source`` into ``.partial/`` of the shared root (``target``'s
    grandparent), check it, rename it to ``target`` (one step: never a half-copied
    run), then move ``source`` to ``aside``.

    Raises:
        FileExistsError: ``target`` or ``aside`` is taken; nothing was moved.
        MoveError: The copy would leave the share under its free-space floor (nothing
            copied), or it failed or differs; ``source`` is where it was, and a
            partial copy, left in ``.partial/``, is named.
    """
    for taken in (target, aside):
        if taken.exists():
            raise FileExistsError(f"{taken} exists; nothing was moved")
    partial = target.parent.parent / ".partial"  # never among the runs read
    for folder in (target.parent, partial):
        folder.mkdir(parents=True, exist_ok=True)
    _room(source, partial)
    name = f"{target.parent.name}_{target.name}_{_stamp()}-{os.getpid()}"
    part = partial / f"{name}-{next(_PARTS)}"
    try:
        _copy(source, part)
        _check(source, part)
    except (OSError, MoveError) as error:
        why = f"{source} -> {target}: {error}; the VM copy is in place"
        raise MoveError(f"{why}, the partial copy at {part}") from error
    os.rename(part, target)
    aside.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(source, aside)
    return target


def _extras(
    job_id: str, results: Path, shared: Path, open_files: Iterable[int]
) -> list[Path]:
    """The job's logs and rerun reports, except files this process still writes."""
    writing = [os.fstat(fd) for fd in open_files]
    moved = []
    for kind, pattern in (
        ("run_logs", f"*_{job_id}_*.log"),
        ("reruns", f"*_{job_id}_*"),
    ):
        for path in sorted((results / kind).glob(pattern)):
            if any(os.path.samestat(path.stat(), mine) for mine in writing):
                continue  # run_jobs.py's own log: `run_jobs.py --move` takes it later
            aside = results / "moved_to_shared" / kind / path.name
            moved.append(publish(path, shared / kind / path.name, aside))
    return moved


def finished(
    job_id: str, results: Path, shared: Path, open_files: Iterable[int] = (1, 2)
) -> list[Path]:
    """Move a finished run (if still on the VM), then its logs and rerun reports.

    Args:
        job_id: The run.
        results: The VM's results root.
        shared: The shared results root.
        open_files: File descriptors whose files stay (this process's own log).

    Returns:
        The shared paths written.

    Raises:
        MoveError: The run has no ``score.json``, or a copy failed.
        FileExistsError: A name clash in ``shared``.
    """
    folder, moved = results / "runs" / job_id, []
    if folder.exists():
        if not (folder / "score.json").exists():
            raise MoveError(f"{folder} has no score.json: not finished; see stopped()")
        aside = results / "moved_to_shared" / job_id
        moved.append(publish(folder, shared / "runs" / job_id, aside))
    return moved + _extras(job_id, results, shared, open_files)


def stopped(
    job_id: str,
    results: Path,
    shared: Path,
    open_files: Iterable[int] = (1, 2),
    note: str = "",
) -> Path:
    """Archive a run that stopped before it finished, with a line in the archive's
    README; its logs and rerun reports go too. Returns its new folder."""
    archive = shared / "archive"
    name = f"{job_id}_{_stamp()}" if (archive / job_id).exists() else job_id
    target = publish(
        results / "runs" / job_id, archive / name, results / "archive" / name
    )
    _readme_line(archive / "README.md", target, note)
    _extras(job_id, results, shared, open_files)
    return target


def _last_event(path: Path) -> str:
    """ "arm, hour h, kind" of the last whole line of an event log."""
    if not path.exists() or not path.stat().st_size:
        return "no events"
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - TAIL_BYTES))
        lines = handle.read().splitlines()[-2:]
    for line in reversed(lines):
        try:
            last = json.loads(line)
        except ValueError:  # a line cut off where the run stopped
            continue
        return f"{last['arm']}, {last['t_h']:,.0f} h, {last['kind']}"
    return "no whole last line"


def _readme_line(readme: Path, folder: Path, note: str = "") -> None:
    """Add the archived run's row after the last row of the README's table."""
    path = folder / "provenance.json"
    prov = json.loads(path.read_text()) if path.exists() else {}
    started = prov.get("started_utc")
    started = (
        datetime.fromisoformat(started).strftime("%b %d %H:%M") if started else "?"
    )
    cells = [folder.name, started, prov.get("code_version", "?")]
    last = _last_event(folder / "events.jsonl") + (f"; {note}" if note else "")
    cells += [prov.get("continued_from") or "—", last]
    row = "| " + " | ".join(cells) + " |"
    lines = readme.read_text().splitlines() if readme.exists() else ["# Archive", ""]
    rows = [i for i, line in enumerate(lines) if line.startswith("|")]
    if not rows:
        header = "| Run | Started (UTC) | Code | Continues from | Last event |"
        lines += [header, "|---|---|---|---|---|"]
        rows = [len(lines) - 1]
    lines.insert(rows[-1] + 1, row)
    readme.write_text("\n".join(lines) + "\n")


def run_and_move(
    files: list[Path],
    workers: int = 1,
    shard: str = "1/1",
    results: Path = RESULTS_DIR,
    shared: Path | None = SHARED,
    add: Callable[[str], None] | None = None,
    say: Callable[[str], None] = log.info,
) -> tuple[dict[str, str], int]:
    """:func:`run_files`, with a stopped attempt of each job archived first and each
    finished run moved after (then ``add(job_id)``: the explorer; its failure is said,
    not raised). A job that fails still raises, once the finished ones have moved.

    Returns:
        Job file -> job id, and 0, or :data:`MOVE_FAILED` if a move failed.
    """
    if shared is None or Path(shared).resolve() == Path(results).resolve():
        return run_files(files, workers, shard, results), 0
    ids = [Job(tomllib.loads(p.read_text())).job_id for p in shard_files(files, shard)]
    for job_id in dict.fromkeys(ids):
        folder = results / "runs" / job_id
        if folder.exists() and not (folder / "score.json").exists():
            say(f"archived a stopped attempt: {stopped(job_id, results, shared)}")
    failed = []
    try:
        done = run_files(files, workers, shard, results)
    finally:
        for job_id in dict.fromkeys(ids):
            failed += _move(job_id, results, shared, add, say)
    halted = [i for i in ids if (results / "runs" / i / saves.STOPPED).exists()]
    for job_id in halted:
        say(f"stopped {job_id}: resume it with continue_from = {job_id!r}")
    return done, MOVE_FAILED if failed else STOPPED if halted else 0


def _move(job_id: str, results: Path, shared: Path, add, say) -> list[str]:
    """Move one finished job; the reason if it failed (never raised)."""
    if not (results / "runs" / job_id / "score.json").exists():
        return []  # not finished here: stopped, or already in the shared folder
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        moved = finished(job_id, results, shared)
    except (OSError, MoveError) as error:
        say(f"move failed for {job_id}: {type(error).__name__}: {error}")
        return [str(error)]
    say(f"moved {job_id}: {', '.join(map(str, moved))}")
    prov = json.loads((shared / "runs" / job_id / "provenance.json").read_text())
    resumed = prov.get("resumed_from")  # its events are in this run's log now
    if resumed and (results / "runs" / resumed).exists():
        try:
            note = f"resumed by {job_id}"
            say(f"archived {resumed}: {stopped(resumed, results, shared, note=note)}")
        except (OSError, MoveError) as error:
            say(f"archive failed for {resumed}: {type(error).__name__}: {error}")
            return [str(error)]
    try:
        if add is not None:
            add(job_id)
    except Exception as error:  # the page is a by-product: the run stands
        say(f"explorer --add {job_id} failed: {type(error).__name__}: {error}")
    return []
