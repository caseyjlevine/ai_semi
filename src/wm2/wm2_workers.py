"""Worker pools for WM2's long jobs: spawned workers, progress lines and a watchdog.

Forking a parent that has run torch can deadlock the child: OpenMP's thread pool does
not survive ``fork``, so the child blocks on its first parallel op. gate-baselines hung
for 2 h this way (Nov 15): WM1 was refit in the parent, then 8 forked workers slept on a
futex. So every pool here *spawns* fresh interpreters, each running torch on one
thread. A watchdog kills the workers and raises when nothing finishes or reports for
``stall_min`` minutes.

Spawned workers import the project's code from disk. :class:`WorkerPool` starts all of
them on entry and waits until each has loaded its code (and any ``preload`` modules
that are otherwise imported lazily), so the code only has to stay unchanged while the
pool starts, as it did with fork.
"""

from __future__ import annotations

import importlib
import multiprocessing
import os
import queue as queue_module
import time
from collections.abc import Callable, Hashable, Iterable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Any

SPAWN = multiprocessing.get_context("spawn")
POLL_S = 5.0
_READY = "__ready__"
_progress = None  # this worker's queue to the parent (set by _init_worker)


class Stalled(RuntimeError):
    """Nothing finished or reported within the watchdog limit."""


def _init_worker(progress, torch_threads: int | None, preload: tuple[str, ...]):
    global _progress
    _progress = progress
    if torch_threads is not None:
        import torch

        torch.set_num_threads(torch_threads)
    for name in preload:
        importlib.import_module(name)
    progress.put((_READY, os.getpid()))


def _noop() -> int:
    return os.getpid()


def report(message: str) -> None:
    """From inside a worker: send a progress line to the parent (also a heartbeat)."""
    if _progress is not None:
        _progress.put(("message", message))


class WorkerPool:
    """Spawned worker processes, all started and loaded on entry.

    Args:
        workers: Number of processes.
        label: Prefix of the progress lines.
        stall_min: Watchdog limit, minutes: startup and every :meth:`run` fail if
            nothing finishes or reports for this long.
        torch_threads: Torch threads per worker (``None``: don't import torch).
        preload: Modules each worker imports at start (ones the jobs would
            otherwise import lazily, later).

    Raises:
        Stalled: If the workers do not all start within ``stall_min``.
    """

    def __init__(
        self,
        workers: int,
        label: str,
        stall_min: float,
        torch_threads: int | None = 1,
        preload: Iterable[str] = (),
    ) -> None:
        if workers < 1 or not stall_min > 0:
            raise ValueError(
                f"need workers >= 1 and stall_min > 0, got {workers}, {stall_min}"
            )
        self.workers, self.label, self.stall_min = workers, label, stall_min
        self.torch_threads, self.preload = torch_threads, tuple(preload)
        self.pool: ProcessPoolExecutor | None = None
        self.progress = None

    def __enter__(self) -> WorkerPool:
        started = time.time()
        self.progress = SPAWN.Queue()
        self.pool = ProcessPoolExecutor(
            self.workers,
            mp_context=SPAWN,
            initializer=_init_worker,
            initargs=(self.progress, self.torch_threads, self.preload),
        )
        try:
            # Spawned pools start a worker per submit while none is idle, so these
            # no-ops start all of them; each reports once its initializer is done.
            noops = [self.pool.submit(_noop) for _ in range(self.workers)]
            ready = 0
            while ready < self.workers:
                try:
                    kind, _ = self.progress.get(timeout=POLL_S)
                    ready += kind == _READY
                except queue_module.Empty:
                    pass
                for future in noops:  # a worker that died at start breaks the pool
                    if future.done() and future.exception() is not None:
                        raise future.exception()
                if ready < self.workers and time.time() - started > self.stall_min * 60:
                    raise Stalled(
                        f"{self.label}: {ready} of {self.workers} workers ready "
                        f"after {self.stall_min} min"
                    )
        except BaseException:
            self._kill()
            raise
        self._print(f"{self.workers} workers ready ({time.time() - started:.0f} s)")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self._kill()
        else:
            self.pool.shutdown(wait=True)

    def _print(self, line: str) -> None:
        print(f"[{self.label}] {line}", flush=True)

    def _drain(self) -> int:
        """Print the workers' progress lines; return how many arrived."""
        count = 0
        while True:
            try:
                kind, payload = self.progress.get_nowait()
            except queue_module.Empty:
                return count
            if kind != _READY:
                self._print(str(payload))
            count += 1

    def _kill(self) -> None:
        """Kill every worker (a hung one never returns) and drop queued jobs."""
        if self.pool is None:
            return
        # ProcessPoolExecutor has no public kill before Python 3.14.
        for process in list((self.pool._processes or {}).values()):
            process.kill()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def run(
        self, fn: Callable[..., Any], jobs: dict[Hashable, tuple], every: int = 1
    ) -> dict[Hashable, Any]:
        """``fn(*args)`` for every job; results by job key.

        Prints ``[label] i/n done, last <key> (s)`` as jobs finish (every ``every``-th
        and the last) and every line workers send with :func:`report`.

        Raises:
            Stalled: If no job finishes and no worker reports for ``stall_min``
                minutes. The workers are killed first.
            Exception: A worker's exception, re-raised after killing the others.
        """
        started = last = time.time()
        futures = {self.pool.submit(fn, *args): key for key, args in jobs.items()}
        pending, results = set(futures), {}
        poll = min(POLL_S, self.stall_min * 60 / 2)
        while pending:
            done, pending = wait(pending, timeout=poll, return_when=FIRST_COMPLETED)
            if self._drain():
                last = time.time()
            for future in done:
                key = futures[future]
                results[key] = future.result()
                last = time.time()
                n = len(results)
                if n % every == 0 or n == len(jobs):
                    self._print(
                        f"{n}/{len(jobs)} done, last {key} ({last - started:.0f} s)"
                    )
            if pending and time.time() - last > self.stall_min * 60:
                raise Stalled(
                    f"{self.label}: nothing finished or reported for "
                    f"{self.stall_min} min; {len(pending)} of {len(jobs)} jobs pending"
                )
        return results
