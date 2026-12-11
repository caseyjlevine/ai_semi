"""Finished runs move to the shared folder; stopped runs go to its archive."""

from __future__ import annotations

import json
import os
import shutil
from types import SimpleNamespace

import pytest

from ai_semi import config, moves

JOB = "abc123def456"


@pytest.fixture(autouse=True)
def temp_roots(tmp_path, monkeypatch):
    """These tests use temp roots only, never local.toml's (the
    forked arms inherit the patch); every call below also names its roots."""
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "vm")
    monkeypatch.setattr(config, "EARLIER_RESULTS", (tmp_path / "shared",))


def vm_run(
    results, job_id: str = JOB, finished: bool = True, stamp: str = "20261127-045146"
) -> dict:
    """A run folder on the VM, a log and rerun reports; the bytes and times written."""
    folder = results / "runs" / job_id
    (folder / "agents" / "kept" / "blobs").mkdir(parents=True)
    provenance = {"started_utc": "2026-11-27T04:51:46+00:00", "code_version": "c0de"}
    files = {
        "provenance.json": json.dumps(provenance | {"continued_from": "prev00000000"}),
        "events.jsonl": '{"t_h": 1.0, "arm": "agents", "kind": "wake"}\n'
        '{"t_h": 1812.4, "arm": "agents", "kind": "llm_call"}\n',
        "agents/kept/blobs/ab": "x" * 5000,
        "agents/state.pkl": "\x00\x01",
    }
    files |= {"score.json": "{}"} if finished else {}
    for i, (name, text) in enumerate(files.items()):
        (folder / name).write_text(text)
        os.utime(folder / name, ns=(10**18 + i, 10**18 + i))
    (results / "run_logs").mkdir(parents=True, exist_ok=True)
    (results / "run_logs" / f"ctx_4_{job_id}_{stamp}.log").write_text("ok\n")
    for name in (f"{stamp}_{job_id}_agents", f"{stamp}_other_agents"):
        (results / "reruns" / name).mkdir(parents=True, exist_ok=True)
        (results / "reruns" / name / "report.json").write_text(name)
    return {name: (text, 10**18 + i) for i, (name, text) in enumerate(files.items())}


def test_finished_run_moves_whole_with_its_log_and_reruns_and_the_vm_copy_aside(
    tmp_path,
):
    vm, shared = tmp_path / "vm", tmp_path / "shared"
    written = vm_run(vm)
    moved = moves.finished(JOB, vm, shared)
    run = shared / "runs" / JOB
    assert moved[0] == run and not (vm / "runs" / JOB).exists()
    for name, (text, time_ns) in written.items():
        assert (run / name).read_text() == text  # byte for byte
        assert (run / name).stat().st_mtime_ns == time_ns  # files and their times
        assert (vm / "moved_to_shared" / JOB / name).read_text() == text  # set aside
    log = f"ctx_4_{JOB}_20261127-045146.log"
    assert (shared / "run_logs" / log).read_text() == "ok\n"
    assert (vm / "moved_to_shared" / "run_logs" / log).exists()
    mine = f"20261127-045146_{JOB}_agents"
    assert (shared / "reruns" / mine / "report.json").read_text() == mine
    assert (vm / "reruns" / "20261127-045146_other_agents").exists()  # not this run's
    assert list((shared / ".partial").iterdir()) == []  # no temporary copy left


def test_finished_run_leaves_the_log_this_process_writes_to(tmp_path):
    # run_jobs.py writes to its own log until it exits: `run_jobs.py --move` moves it
    vm, shared = tmp_path / "vm", tmp_path / "shared"
    vm_run(vm)
    log = vm / "run_logs" / f"ctx_4_{JOB}_20261127-045146.log"
    with log.open("a") as handle:
        moves.finished(JOB, vm, shared, open_files=[handle.fileno()])
    assert log.exists() and not (shared / "run_logs").exists()


def test_a_name_clash_fails_and_overwrites_nothing(tmp_path):
    vm, shared = tmp_path / "vm", tmp_path / "shared"
    vm_run(vm)
    (shared / "runs" / JOB).mkdir(parents=True)
    (shared / "runs" / JOB / "score.json").write_text("theirs")
    with pytest.raises(FileExistsError, match="nothing was moved"):
        moves.finished(JOB, vm, shared)
    assert (shared / "runs" / JOB / "score.json").read_text() == "theirs"
    assert (vm / "runs" / JOB / "score.json").read_text() == "{}"  # still on the VM


def test_a_copy_error_or_a_wrong_byte_leaves_the_vm_copy_and_a_retry_works(
    tmp_path, monkeypatch
):
    vm, shared = tmp_path / "vm", tmp_path / "shared"
    written = vm_run(vm)
    copy = shutil.copyfile

    def full_disk(source, target, **kwargs):
        if str(source).endswith("blobs/ab"):
            raise OSError(28, "No space left on device")
        return copy(source, target, **kwargs)

    def one_wrong_byte(source, target, **kwargs):
        copy(source, target, **kwargs)
        if str(source).endswith("state.pkl"):
            with open(target, "r+b") as handle:
                handle.write(b"\x09")

    for broken, said in ((full_disk, "No space left"), (one_wrong_byte, "differs")):
        monkeypatch.setattr(moves.shutil, "copyfile", broken)
        with pytest.raises(moves.MoveError, match=said):
            moves.finished(JOB, vm, shared)
        assert not (shared / "runs" / JOB).exists()  # published only once verified
        assert (vm / "runs" / JOB / "score.json").exists()
    assert list((shared / "runs").iterdir()) == []  # partial copies: not among runs
    assert len(list((shared / ".partial").iterdir())) == 2
    monkeypatch.setattr(moves.shutil, "copyfile", copy)
    moves.finished(JOB, vm, shared)  # a partial copy never blocks the retry
    assert (shared / "runs" / JOB / "events.jsonl").read_text() == written[
        "events.jsonl"
    ][0]


def test_a_run_without_a_score_is_never_moved_into_runs(tmp_path):
    vm, shared = tmp_path / "vm", tmp_path / "shared"
    vm_run(vm, finished=False)
    with pytest.raises(moves.MoveError, match="not finished"):
        moves.finished(JOB, vm, shared)
    assert not (shared / "runs").exists()


def test_a_stopped_run_goes_to_the_archive_with_a_readme_line(tmp_path):
    # Results of broken runs go to a folder called "archive"
    vm, shared = tmp_path / "vm", tmp_path / "shared"
    (shared / "archive").mkdir(parents=True)
    readme = (
        "# Archive: broken runs\n\n| Run | Started (UTC) | Code | Continues from | "
        "Last event before it stopped |\n|---|---|---|---|---|\n"
        "| cc3fbed4a299 | Nov 21 22:15 | bd7b94a28344 | — | agents, 613 h |\n\n"
        "**Not archived:** older code's results.\n"
    )
    (shared / "archive" / "README.md").write_text(readme)
    vm_run(vm, finished=False)
    target = moves.stopped(JOB, vm, shared)
    assert target == shared / "archive" / JOB and (target / "events.jsonl").exists()
    assert (vm / "archive" / JOB / "events.jsonl").exists()  # the VM copy, set aside
    assert not (vm / "runs" / JOB).exists()
    row = f"| {JOB} | Nov 27 04:51 | c0de | prev00000000 | agents, 1,812 h, llm_call |"
    lines = (shared / "archive" / "README.md").read_text().splitlines()
    assert lines[5] == row and lines[-1] == "**Not archived:** older code's results."
    assert (shared / "run_logs" / f"ctx_4_{JOB}_20261127-045146.log").exists()
    vm_run(vm, finished=False, stamp="20261128-000000")  # the same job stops again
    again = moves.stopped(JOB, vm, shared)
    assert again.name.startswith(f"{JOB}_") and (target / "events.jsonl").exists()


@pytest.mark.smoke
def test_run_and_move_archives_a_stopped_attempt_runs_moves_and_adds_to_explorer(
    tmp_path,
):
    vm, shared = tmp_path / "vm", tmp_path / "shared"
    (tmp_path / "job.toml").write_text("[run.job]\nseed = 3\ndays = 1\ndev = true\n")
    job_id = moves.Job({"run": {"job": {"seed": 3, "days": 1, "dev": True}}}).job_id
    vm_run(vm, job_id, finished=False)  # an earlier attempt that stopped
    added = []
    ids, code = moves.run_and_move([tmp_path / "job.toml"], results=vm, shared=shared,
                                   add=added.append)  # fmt: skip
    assert code == 0 and list(ids.values()) == [job_id] and added == [job_id]
    assert (shared / "archive" / job_id / "events.jsonl").exists()
    assert (shared / "runs" / job_id / "score.json").exists()
    assert (vm / "moved_to_shared" / job_id / "score.json").exists()
    assert not (vm / "runs" / job_id).exists()
    # Finished and moved: reused from the shared copy, never run again
    ids, code = moves.run_and_move([tmp_path / "job.toml"], results=vm, shared=shared,
                                   add=added.append)  # fmt: skip
    assert code == 0 and added == [job_id] and not (vm / "runs" / job_id).exists()


def test_run_and_move_exits_apart_when_only_the_move_fails(tmp_path):
    # A finished run whose move fails isn't a failed run
    vm, shared = tmp_path / "vm", tmp_path / "shared"
    (tmp_path / "job.toml").write_text("[run.job]\nseed = 3\ndays = 1\ndev = true\n")
    job_id = moves.Job({"run": {"job": {"seed": 3, "days": 1, "dev": True}}}).job_id
    vm_run(vm, job_id)  # finished before: reused, then moved

    def broken(job_id):
        raise RuntimeError("explorer: no page yet")

    files = [tmp_path / "job.toml"]
    ids, code = moves.run_and_move(files, results=vm, shared=shared, add=broken)
    assert code == 0 and (shared / "runs" / job_id / "score.json").exists()
    vm_run(vm, job_id, stamp="20261128-000000")  # on the VM again: a name clash
    added = []
    ids, code = moves.run_and_move(files, results=vm, shared=shared, add=added.append)
    assert code == moves.MOVE_FAILED and added == []
    assert (vm / "runs" / job_id / "score.json").exists()


def test_a_move_that_would_leave_the_share_under_its_floor_copies_nothing(
    tmp_path, monkeypatch
):
    # The share had 42 GB free: if the copy would leave less than 20 GB (a setting),
    # nothing is copied; the run stays on the VM and the log says so
    vm, shared = tmp_path / "vm", tmp_path / "shared"
    vm_run(vm)
    run = vm / "runs" / JOB
    size = sum(p.stat().st_size for p in run.rglob("*") if p.is_file())
    floor = int(config.load("moves")["min_free_gb"] * 10**9)
    for free in (floor + size - 1, floor + size):
        monkeypatch.setattr(
            moves.shutil,
            "disk_usage",
            lambda path, free=free: SimpleNamespace(free=free),
        )
        said: list[str] = []
        failed = moves._move(JOB, vm, shared, None, said.append)
        if free < floor + size:  # short by one byte: refused, as a failed copy is
            assert failed and "move failed" in said[0] and "floor" in said[0]
            assert (run / "score.json").exists()
            assert not (shared / "runs" / JOB).exists()  # its empty folders may be
            partial = shared / ".partial"
            assert not partial.exists() or not list(partial.iterdir())
    assert failed == [] and (shared / "runs" / JOB / "score.json").exists()
