"""Every arm saves itself each fab day, and a stopped or killed job
resumes on new code, logging and scoring its block as if it had been left alone."""

from __future__ import annotations

import gzip
import json
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from ai_semi import moves, saves
from ai_semi.agents.memory import ToolLibrary
from ai_semi.agents.past import PastWork
from ai_semi.config import ROOT
from ai_semi.context import EventLog
from ai_semi.job import Job

ARMS = ["status_quo", "spc", "agents"]
RUN = {"days": 3, "dev": True, "arms": ARMS, "explorer": True}
APPENDED = ("transcript.jsonl", "library/library.jsonl", "cases/cases.jsonl")
APPENDED += ("past/past.jsonl",)


def by_arm(folder: Path) -> dict[str, list[dict]]:
    """Each arm's events in order, without the wall clock (arms interleave freely)."""
    out: dict[str, list[dict]] = {}
    for event in EventLog.read(folder / "events.jsonl"):
        event.pop("wall_utc")
        if event["kind"] == "wm_fit":  # its wall seconds; the fits are compared whole
            event["data"].pop("seconds")
        out.setdefault(event["arm"], []).append(event)
    return out


def rows_by_arm(folder: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with gzip.open(folder / "rows.jsonl.gz", "rt") as handle:
        for line in handle:
            out.setdefault(json.loads(line)["arm"], []).append(line)
    return out


def records(folder: Path) -> dict[str, str]:
    """The agents arm's appended records, whole."""
    arm = folder / "agents"
    return {n: (arm / n).read_text() for n in APPENDED if (arm / n).exists()}


def calls(folder: Path) -> list[tuple[str, str]]:
    """The agents' kept code runs: (call, kind); their wall times differ."""
    index = folder / "agents" / "kept" / "index.jsonl"
    lines = index.read_text().splitlines() if index.exists() else []
    return [(r.get("call"), r["kind"]) for r in map(json.loads, lines)]


@pytest.fixture(scope="module")
def alone(tmp_path_factory, tables) -> tuple[dict, Path]:
    """The job left alone: its result and folder."""
    job = Job({"run": {"job": RUN}}, tmp_path_factory.mktemp("alone"), tables)
    return job.run(), job.folder


def resumed(results: Path, stopped: Job, tables) -> Job:
    """A new job continuing the stopped one, as new code would (only its id differs)."""
    job = Job(
        {"run": {"job": RUN | {"continue_from": stopped.job_id}}}, results, tables
    )
    return job


def same_as_alone(job: Job, result: dict, alone: tuple[dict, Path]) -> None:
    expected, left = alone
    assert result == expected  # the whole block's score, truth and money
    assert by_arm(job.folder) == by_arm(left)
    assert rows_by_arm(job.folder) == rows_by_arm(left)
    assert records(job.folder) == records(left) and calls(job.folder) == calls(left)
    for arm in ARMS:  # finished: each arm's day saves give way to its state.pkl
        assert (job.folder / arm / "state.pkl").exists()
        assert not (job.folder / arm / saves.SAVES).exists()


@pytest.mark.smoke
def test_a_job_stopped_after_day_1_and_resumed_logs_and_scores_as_one_left_alone(
    tmp_path, tables, alone
):
    first = Job({"run": {"job": RUN}}, tmp_path, tables)
    first.folder.mkdir(parents=True)
    (
        first.folder / saves.STOP
    ).touch()  # asked before it starts: each arm stops at day 1
    stopped = first.run()["stopped"]
    assert set(stopped) == set(ARMS) and all(24.0 <= h < 48.0 for h in stopped.values())
    assert not (first.folder / "score.json").exists()
    record = json.loads((first.folder / saves.STOPPED).read_text())
    assert record["at_h"] == stopped and not (first.folder / saves.STOP).exists()
    with pytest.raises(
        moves.MoveError, match="not finished"
    ):  # never moved as finished
        moves.finished(first.job_id, tmp_path, tmp_path / "shared")
    with pytest.raises(ValueError, match="settings"):  # resumed only as it was
        Job({"run": {"job": RUN | {"continue_from": first.job_id, "seed": 7}}},
            tmp_path).run()  # fmt: skip

    second = resumed(tmp_path, first, tables)
    same_as_alone(second, second.run(), alone)
    prov = json.loads((second.folder / "provenance.json").read_text())
    assert prov["resumed_from"] == first.job_id and prov["resumed_at_h"] == stopped
    assert prov["code_versions"] == {
        first.job_id: first.code,
        second.job_id: second.code,
    }
    assert prov["continued_from"] is None and prov["count_from_h"] is None
    meta = json.loads((second.folder / "explorer_run.json").read_text())["meta"]
    assert meta["resumed_from"] == first.job_id and meta["resumed_at_h"] == stopped


@pytest.mark.smoke
def test_a_job_killed_mid_day_resumes_from_its_last_completed_day(
    tmp_path, tables, alone
):
    first = Job({"run": {"job": RUN}}, tmp_path, tables)
    code = (  # temp roots only, in the job and its forked arms
        "import sys; from pathlib import Path; from ai_semi import config\n"
        "config.EARLIER_RESULTS = (Path(sys.argv[2]),)\n"
        "from ai_semi.job import Job\n"
        f"Job({{'run': {{'job': {RUN!r}}}}}, Path(sys.argv[1])).run()\n"
    )
    env = os.environ | {
        "PYTHONPATH": str(ROOT / "src"),
        "AI_SEMI_RESULTS": str(tmp_path),
    }
    args = [sys.executable, "-c", code, str(tmp_path), str(tmp_path / "earlier")]
    proc = subprocess.Popen(args, env=env, start_new_session=True)  # one group: all die
    try:  # killed once the agents arm is past its first save: mid fab day 2
        while proc.poll() is None and not saves.latest(first.folder / "agents"):
            time.sleep(0.2)
        time.sleep(0.5)
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    assert proc.returncode == -signal.SIGKILL, "the job finished before it was killed"
    last = {arm: saves.latest(first.folder / arm) for arm in ARMS}
    assert all(last.values()) and not (first.folder / saves.STOPPED).exists()
    second = resumed(tmp_path, first, tables)
    same_as_alone(second, second.run(), alone)
    prov = json.loads((second.folder / "provenance.json").read_text())
    assert prov["resumed_at_h"] == {a: saves.hour(p) for a, p in last.items()}


def wm2_fits(folder: Path, arm: str) -> list[tuple[float, Any]]:
    """An arm's WM2 fits at its end: hour, members' weights, references, scaler."""
    state = pickle.loads((folder / arm / "state.pkl").read_bytes())
    if "wm2" not in state["ranker"]:  # status quo never asks it, so it never fits
        return []
    _, wm2 = state["ranker"]["wm2"]
    keep = ("members", "refs", "scaler")
    fits = [(f["fitted_at_h"], {k: f[k] for k in keep}) for f in wm2["chain"]["fits"]]
    return fits + [("switch", wm2["switch"])]


def same_values(a: Any, b: Any) -> bool:
    """Equal, tensor by tensor and array by array (a NaN equals a NaN: WM2's scaler
    keeps NaN for a column with too few values)."""
    import numpy as np
    import torch

    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
    if isinstance(a, float) and isinstance(b, float) and a != a:
        return b != b
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_values(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(map(same_values, a, b))
    return a == b


@pytest.mark.smoke
def test_wm2_fits_before_and_after_a_resume_match_one_left_alone(tmp_path, tables):
    """Block runs rank with WM2, which a stop must not break: a job stopped after its
    48 h refit carries that fit, and its resume refits as the job left alone does,
    weight for weight (seed + 1000 k + i per refit; the equality isn't loosened)."""
    run = RUN | {"days": 5, "ranker": "wm2", "arms": ["status_quo", "agents"]}
    left = Job({"run": {"job": run}}, tmp_path / "alone", tables)
    expected = left.run()
    first = Job({"run": {"job": run}}, tmp_path, tables)
    ended = threading.Event()

    def ask_after_48_h() -> None:  # the agents arm then stops at its next save
        while not ended.is_set():
            last = saves.latest(first.folder / "agents")
            if last is not None and saves.hour(last) >= 48.0:
                (first.folder / saves.STOP).touch()
                return
            time.sleep(0.1)

    watcher = threading.Thread(target=ask_after_48_h, daemon=True)
    watcher.start()
    try:
        stopped = first.run()["stopped"]
    finally:
        ended.set()
    again = {"run": {"job": run | {"continue_from": first.job_id}}}
    second = Job(again, tmp_path, tables)
    assert second.run() == expected
    fits = wm2_fits(left.folder, "agents")
    hours = [h for h, _ in fits[:-1]]
    assert any(h < stopped["agents"] for h in hours), (hours, stopped)
    assert any(h > stopped["agents"] for h in hours), (hours, stopped)
    for arm in run["arms"]:
        assert same_values(wm2_fits(second.folder, arm), wm2_fits(left.folder, arm))
    assert by_arm(second.folder) == by_arm(left.folder)
    assert rows_by_arm(second.folder) == rows_by_arm(left.folder)


def test_a_save_is_whole_or_absent_and_the_two_slots_take_turns(tmp_path):
    arm = tmp_path / "agents"
    (arm / "library").mkdir(parents=True)
    (arm / "library" / "library.jsonl").write_text('{"event": "promote"}\n')

    def line(path: str) -> None:
        Path(path).write_bytes(b"fab")

    def dies(path: str) -> None:
        Path(path).write_bytes(b"f")
        raise OSError(28, "No space left on device")

    one = saves.write(arm, 24.5, {"loop": 1}, line, {"events": 3, "rows": 9})
    assert saves.latest(arm) == one and saves.hour(one) == 24.5
    with pytest.raises(OSError, match="No space"):
        saves.write(arm, 48.0, {"loop": 2}, dies, {"events": 5, "rows": 12})
    assert saves.latest(arm) == one  # a half-written save is never the latest
    two = saves.write(arm, 49.0, {"loop": 3}, line, {"events": 6, "rows": 14})
    assert two != one and saves.latest(arm) == two  # the half-written slot, rewritten
    assert sorted(p.name for p in (arm / saves.SAVES).iterdir()) == list(saves.SLOTS)
    saved = saves.read(two)
    assert saved["loop"] == 3 and saved["events"] == 6 and saved["at_h"] == 49.0
    assert saved["files"] == {"library/library.jsonl": 21}
    assert (two / saves.LINE).read_bytes() == b"fab"


def test_appended_files_are_carried_to_their_saved_size_and_kept_calls_name_their_job(
    tmp_path,
):
    old, new = (
        tmp_path / "runs" / "aaaa" / "agents",
        tmp_path / "runs" / "bbbb" / "agents",
    )
    for name in ("library", "kept", "sandbox_work"):
        (old / name).mkdir(parents=True)
    (old / "transcript.jsonl").write_text('{"n": 0}\n{"n": 1}\n')
    (old / "library" / "library.jsonl").write_text('{"event": "promote"}\n')
    index = '{"call": "000001", "kind": "fit"}\n'
    (old / "kept" / "index.jsonl").write_text(index)
    (old / "sandbox_work" / "sensor.pkl").write_bytes(b"x")  # rewritten each call
    sizes = saves.appended(old)
    assert set(sizes) == {
        "transcript.jsonl",
        "library/library.jsonl",
        "kept/index.jsonl",
    }
    with (old / "transcript.jsonl").open("a") as handle:  # logged after the save
        handle.write('{"n": 2}\n')
    with (old / "kept" / "index.jsonl").open("a") as handle:
        handle.write('{"call": "000002", "kind": "value"}\n{"call": "0000')  # torn
    saves.carry(old, new, sizes)
    assert (new / "transcript.jsonl").read_text() == '{"n": 0}\n{"n": 1}\n'
    kept = [
        json.loads(x) for x in (new / "kept" / "index.jsonl").read_text().splitlines()
    ]
    assert kept == [{"call": "000001", "kind": "fit", "job": "aaaa"}]  # its blobs: aaaa
    again = tmp_path / "runs" / "cccc" / "agents"  # a resumed job resumed again
    saves.carry(new, again, saves.appended(new))
    assert (again / "kept" / "index.jsonl").read_text() == (
        new / "kept" / "index.jsonl"
    ).read_text()  # still aaaa's blobs


def test_resumed_stores_read_their_own_carried_file_and_keep_their_block(tmp_path):
    folder = tmp_path / "runs" / "bbbb" / "agents"
    (folder / "library").mkdir(parents=True)
    line = {"event": "promote", "key": "k", "t_h": 3.0}
    (folder / "library" / "library.jsonl").write_text(json.dumps(line) + "\n")
    assert ToolLibrary(folder / "library", "none").records == [line]
    (folder / "past").mkdir()
    carried = [
        {"kind": "block", "block": 2, "job": "aaaa", "from_h": 504.0},
        {"kind": "code", "id": "code 2.1", "block": 2, "t_h": 510.0},
        {"kind": "code", "id": "code 2.2", "block": 2, "t_h": 512.0},
        {"kind": "inspection", "id": "inspection 2.1", "block": 2, "t_h": 514.0},
    ]
    text = "".join(json.dumps(r) + "\n" for r in carried)
    (folder / "past" / "past.jsonl").write_text(text)
    past = PastWork(folder / "past", "none", None, 530.0)
    assert past.records == carried and past.block == 2  # no new block on a resume
    assert past._id("code") == "code 2.3" and past._id("inspection") == "inspection 2.2"
    assert (folder / "past" / "past.jsonl").read_text() == text  # nothing re-written


def test_sigterm_asks_the_job_to_stop_at_its_next_save(tmp_path):
    before = signal.getsignal(signal.SIGTERM)
    with saves.stop_on_sigterm(tmp_path):
        os.kill(os.getpid(), signal.SIGTERM)
        assert saves.stop_asked(tmp_path)
    assert signal.getsignal(signal.SIGTERM) == before


def test_a_stopped_job_stays_on_the_vm_until_the_job_resuming_it_has_moved(tmp_path):
    vm, shared = tmp_path / "vm", tmp_path / "shared"
    for job, files in (
        ("stopped00000", {saves.STOPPED: "{}"}),
        ("resumed00000", {"score.json": "{}"}),
    ):
        (vm / "runs" / job / "agents").mkdir(parents=True)
        prov = {"started_utc": "2026-11-27T12:00:00+00:00", "code_version": "c0de"}
        prov |= {"resumed_from": "stopped00000"} if job.startswith("resumed") else {}
        files |= {"provenance.json": json.dumps(prov), "events.jsonl": ""}
        for name, text in files.items():
            (vm / "runs" / job / name).write_text(text)
    say: list[str] = []
    assert moves._move("stopped00000", vm, shared, None, say.append) == []
    assert (vm / "runs" / "stopped00000").exists()  # not finished: not moved
    assert moves._move("resumed00000", vm, shared, None, say.append) == []
    assert (shared / "runs" / "resumed00000" / "score.json").exists()
    assert (shared / "archive" / "stopped00000" / saves.STOPPED).exists()
    assert not (vm / "runs" / "stopped00000").exists()
    assert "resumed by resumed00000" in (shared / "archive" / "README.md").read_text()
