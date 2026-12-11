"""Day saves, so a stopped or killed run resumes on new code without losing many
simulator days of progress.

Each arm saves itself at every fab day: its method, ranker and loop state, the fab line
(sealed: the source's own process writes it), how many events and rows it has logged,
and the size of each file it appends to. Two slots take turns: a save rewrites the
older one's state file in place, and is whole once the job's log holds everything
before it and its facts are renamed in, so a kill loses at most a fab day (the VM disk
has no TRIM, so each new save file grew the Mac's disk file for good). An older run's
one-folder-per-save saves still resume. A ``STOP`` file in the
job's folder (SIGTERM to the job's process writes one) ends each arm after its next
save. A job ``continue_from`` a stopped one resumes each arm from its last save and
logs and scores the block as if it had never stopped.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import os
import pickle
import shutil
import signal
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DAY_H = 24.0
STOP, STOPPED, SAVES = "STOP", "stopped.json", "saves"
STATE, FACTS, LINE = "state.pkl", "save.json", "sealed/line.pkl"
SLOTS, PENDING = ("slot0", "slot1"), "pending.json"  # a slot's facts until it is whole
PUBLISH_WAIT_S = 600.0  # a forked arm's last save waits this long for the job to log it
KEPT_INDEX = "kept/index.jsonl"
UNCARRIED = {SAVES, "sealed", "sandbox_work", "blobs", "attempts"}  # not appended to


def hour(save: Path) -> float:
    """A save's fab hour: a slot's from its facts, an older save's from its name."""
    if Path(save).name in SLOTS:
        return float(json.loads((Path(save) / FACTS).read_text())["at_h"])
    return float(Path(save).name)


def latest(arm_folder: Path) -> Path | None:
    """An arm's newest whole save (a slot with its facts, or an older run's save; a
    ``.tmp-`` one never finished), or None."""
    folder = Path(arm_folder) / SAVES
    done = (
        [
            p
            for p in folder.iterdir()
            if p.name[0].isdigit() or (p.name in SLOTS and (p / FACTS).exists())
        ]
        if folder.is_dir()
        else []
    )
    return max(done, key=hour, default=None)


def read(save: Path) -> dict[str, Any]:
    """A save's state and facts (hour, counts, appended files)."""
    with (Path(save) / STATE).open("rb") as handle:
        state = pickle.load(handle)
    return state | json.loads((Path(save) / FACTS).read_text())


def appended(arm_folder: Path) -> dict[str, int]:
    """Each file the arm appends to (stores, transcript, kept index): size, bytes."""
    out = {}
    for here, dirs, files in os.walk(arm_folder):
        dirs[:] = sorted(d for d in dirs if d not in UNCARRIED)
        for name in sorted(files):
            rel = (Path(here) / name).relative_to(arm_folder).as_posix()
            if rel != STATE:  # a finished arm's end state
                out[rel] = (Path(here) / name).stat().st_size
    return out


def prepare(
    arm_folder: Path,
    at_h: float,
    state: dict[str, Any],
    line: Callable[[str], Any],
    counts: dict[str, int],
) -> Path:
    """Write an arm's save into the slot not holding its latest; :func:`publish`
    makes it whole. The state file is rewritten in place (cut only after), so the
    slot's disk blocks are reused; it stops being a save before it is touched.

    Args:
        arm_folder: The arm's run folder.
        at_h: The fab hour of the save, h.
        state: Method, ranker and loop state (pickled).
        line: Writes the sealed fab line to the path it is given.
        counts: The arm's ``events`` and ``rows`` logged so far.

    Returns:
        The slot's folder.
    """
    slot = _older_slot(Path(arm_folder))
    (slot / "sealed").mkdir(parents=True, exist_ok=True)
    for stale in (FACTS, PENDING, LINE):  # no longer a save; the source writes anew
        (slot / stale).unlink(missing_ok=True)
    line(str(slot / LINE))
    facts = counts | {"at_h": at_h, "files": appended(arm_folder)}
    fd = os.open(slot / STATE, os.O_RDWR | os.O_CREAT, 0o644)  # no O_TRUNC: in place
    with os.fdopen(fd, "r+b") as handle:
        pickle.dump(state, handle)
        handle.truncate()
        handle.flush()
        os.fsync(handle.fileno())
    with (slot / PENDING).open("x") as handle:
        json.dump(facts, handle)
    return slot


def _older_slot(arm_folder: Path) -> Path:
    """The slot not holding the latest whole save, once the job has made the arm's
    last save whole (a forked arm's goes to the job's process, which logs first).

    Raises:
        RuntimeError: If the last save is still not whole after ``PUBLISH_WAIT_S``.
    """
    deadline = time.monotonic() + PUBLISH_WAIT_S
    while True:
        newest = latest(arm_folder)
        older = SLOTS[1] if newest is not None and newest.name == SLOTS[0] else SLOTS[0]
        slot = arm_folder / SAVES / older
        if not (slot / PENDING).exists():
            return slot
        if time.monotonic() > deadline:
            raise RuntimeError(f"{slot}: the last save was never made whole")
        time.sleep(0.1)


def publish(slot: Path) -> Path:
    """Make a prepared slot whole (its facts renamed in), then remove any save of the
    older form, whole or half-written."""
    slot = Path(slot)
    os.replace(slot / PENDING, slot / FACTS)
    for old in slot.parent.iterdir():
        if old.name not in SLOTS:
            shutil.rmtree(old)
    return slot


def write(
    arm_folder: Path,
    at_h: float,
    state: dict[str, Any],
    line: Callable[[str], Any],
    counts: dict[str, int],
) -> Path:
    """:func:`prepare` then :func:`publish` (an arm whose log is written in-process)."""
    return publish(prepare(arm_folder, at_h, state, line, counts))


def carry(old: Path, new: Path, sizes: dict[str, int]) -> None:
    """Copy a stopped arm's appended files, each to its saved size, into the resuming
    arm's folder. Kept calls name the job whose ``kept/blobs`` hold them."""
    for rel, size in sizes.items():
        with (Path(old) / rel).open("rb") as handle:
            data = handle.read(size)
        if rel == KEPT_INDEX:  # record the job with each call, never re-key
            lines = [json.loads(line) for line in data.splitlines() if line]
            job = Path(old).parent.name
            lines = [r if "job" in r else r | {"job": job} for r in lines]
            data = "".join(json.dumps(r) + "\n" for r in lines).encode()
        target = Path(new) / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(data)


def _events(path: Path) -> Iterator[dict[str, Any]]:
    """A log's whole events (a line cut off by a kill is left out)."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.endswith("\n"):
                yield json.loads(line)


def _rows(path: Path) -> Iterator[str]:
    """A rows file's lines, up to where a killed run's file ends."""
    if not path.exists():
        return
    with contextlib.suppress(EOFError, zlib.error, gzip.BadGzipFile):
        with gzip.open(path, "rt") as handle:
            for line in handle:
                if line.endswith("\n"):
                    yield line


def carry_log(stopped: Path, events: Any, arms: list[str]) -> dict[str, float]:
    """Copy the stopped job's events and rows, per arm, up to each arm's last save,
    into this job's log (``events``: an EventLog). Returns each arm's save hour, h."""
    facts = {
        a: json.loads((latest(Path(stopped) / a) / FACTS).read_text()) for a in arms
    }
    left = {arm: f["events"] for arm, f in facts.items()}
    for event in _events(Path(stopped) / "events.jsonl"):  # in its order: per arm, kept
        if left.get(event["arm"], 0) > 0:
            left[event["arm"]] -= 1
            events.write(event)
    left = {arm: f["rows"] for arm, f in facts.items()}
    rows = []
    for line in _rows(Path(stopped) / "rows.jsonl.gz"):
        arm = json.loads(line)["arm"]
        if left.get(arm, 0) > 0:
            left[arm] -= 1
            rows.append(line)
    events.carry_rows(rows)
    return {arm: f["at_h"] for arm, f in facts.items()}


def stop_asked(job_folder: Path) -> bool:
    """Whether a stop was asked (the ``STOP`` file)."""
    return (Path(job_folder) / STOP).exists()


@contextlib.contextmanager
def stop_on_sigterm(job_folder: Path) -> Iterator[None]:
    """While a job runs, SIGTERM to its process asks for a stop: it writes ``STOP``,
    which the forked arms read at their next save (only in the main thread)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def ask(signum: int, frame: Any) -> None:
        (Path(job_folder) / STOP).touch()

    before = signal.signal(signal.SIGTERM, ask)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, before)


def mark_stopped(job_folder: Path, arms: list[str], code: str) -> dict[str, float]:
    """Record a stopped job (never finished: no score), and take its ``STOP`` file.

    Returns:
        Each arm's last save hour, h (a finished arm's: its end).
    """
    folder = Path(job_folder)
    at_h = {arm: hour(latest(folder / arm)) for arm in arms}
    record = {"stopped_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    record |= {"at_h": at_h, "code_version": code, "asked": stop_asked(folder)}
    with (folder / STOPPED).open("x") as handle:
        json.dump(record, handle, indent=1)
    (folder / STOP).unlink(missing_ok=True)
    return at_h


def drop(job_folder: Path, arms: list[str]) -> None:
    """A finished job's day saves: each arm's ``state.pkl`` and ``sealed/`` replace
    them (the shared folder never gets them)."""
    for arm in arms:
        shutil.rmtree(Path(job_folder) / arm / SAVES, ignore_errors=True)
