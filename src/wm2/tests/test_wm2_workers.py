"""WM2 worker pools: no fork-after-torch deadlock, watchdog, progress lines."""

from __future__ import annotations

import math
import time
from concurrent.futures.process import BrokenProcessPool

import pytest

from wm2.wm2_workers import SPAWN, Stalled, WorkerPool, report


def _heartbeat_sleep(seconds: float, beats: int) -> int:
    """Sleeps ``seconds`` in total, reporting ``beats`` times along the way."""
    for i in range(beats):
        report(f"beat {i}")
        time.sleep(seconds / beats)
    return beats


@pytest.mark.serial
def test_worker_pool_runs_torch_after_parent_torch_op(capsys):
    """Nov 15 deadlock: forked workers hung after the parent ran torch threads.

    Serial: under xdist load two torch workers took over 2 min to start (Nov 16).
    Start limit 10 min (a contended cold start took 4 min); run limit 2 min for a hang.
    """
    import torch

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        x = torch.randn(256, 256)
        assert torch.isfinite((x @ x).sum())  # the parent's thread pool is live
        eye = torch.eye(3)
        with WorkerPool(2, "probe", stall_min=10.0) as pool:
            pool.stall_min = 2.0  # the deadlock shows here, after torch has loaded
            results = pool.run(torch.mm, {i: (eye * i, eye) for i in range(3)})
    finally:
        torch.set_num_threads(threads)
    assert SPAWN.get_start_method() == "spawn"
    for i, out in results.items():
        assert torch.allclose(out, eye * i)
    out = capsys.readouterr().out
    assert "[probe] 2 workers ready" in out and "[probe] 3/3 done" in out


@pytest.mark.serial
def test_worker_pool_watchdog_kills_stalled_job_and_raises():
    started = time.time()
    with pytest.raises(Stalled, match="probe: nothing finished"):
        with WorkerPool(1, "probe", stall_min=1.0, torch_threads=None) as pool:
            pool.stall_min = 0.05  # a short run limit; a slow start can't trip it
            pool.run(time.sleep, {"slow": (120.0,)})
    assert time.time() - started < 60


@pytest.mark.serial
def test_worker_pool_heartbeats_keep_a_long_job_alive(capsys):
    """A job longer than the watchdog limit survives while it reports.

    Beats 1 s apart under a 9 s limit; 15 s exceeds limit + poll, so beats matter.
    Serial: it flaked under xdist load even with the 9 s limit (Nov 16).
    """
    stall_min, seconds, beats = 0.15, 15.0, 15
    with WorkerPool(1, "probe", stall_min=stall_min, torch_threads=None) as pool:
        started = time.time()
        result = pool.run(_heartbeat_sleep, {"long": (seconds, beats)})
        assert time.time() - started > stall_min * 60  # outlived the limit
    assert result == {"long": beats}
    assert f"[probe] beat {beats - 1}" in capsys.readouterr().out


def test_worker_pool_reraises_worker_errors():
    with pytest.raises(ValueError, match="math domain"):
        # Not a timing test: a long start limit, so load can't raise Stalled first.
        with WorkerPool(1, "probe", stall_min=10.0, torch_threads=None) as pool:
            pool.run(math.sqrt, {"bad": (-1.0,)})


@pytest.mark.serial
def test_worker_pool_fails_fast_when_a_worker_cannot_start():
    started = time.time()
    with pytest.raises(BrokenProcessPool):
        with WorkerPool(
            1, "probe", stall_min=2.0, torch_threads=None, preload=("no_such_module",)
        ):
            pass
    assert time.time() - started < 60
