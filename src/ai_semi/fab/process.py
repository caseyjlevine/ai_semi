"""Maintenance policies and the separate-process wrapper for any Source."""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable
from multiprocessing import forkserver
from typing import Any

from ai_semi.interfaces import MaintenancePolicy, Source
from ai_semi.types import Action, Row


class Scheduled(MaintenancePolicy):
    """Wet clean every N wafers, jittered (the fab's preventive schedule)."""

    name = "scheduled"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.every, self.jitter = (
            cfg["wet_clean_interval_wafers"],
            cfg["interval_jitter_frac"],
        )

    def due(self, machine: Any, now_h: float) -> bool:
        return machine.wafers_since_clean >= machine.interval

    def next_interval(self, rng: Any) -> float:
        return self.every * (1.0 + float(rng.uniform(-1, 1)) * self.jitter)


# Only the Source API crosses the pipe, so the parent never sees the sealed plan.
API = (
    "realtime",
    "now_h",
    "horizon_h",
    "entities",
    "advance",
    "act",
    "extend",
    "finish",
    "save",  # a day save of the sealed line, into the arm's save
)


def _serve(conn, make: Callable[[], Source]) -> None:
    source = make()
    while True:
        name, args = conn.recv()
        if name == "close":
            conn.close()
            return
        try:
            if name not in API:
                raise AttributeError(f"{name!r} is not part of the Source API")
            value = getattr(source, name)
            conn.send(("ok", value(*args) if callable(value) else value))
        except Exception as err:  # sent back and raised in the caller
            conn.send(("error", f"{type(err).__name__}: {err}"))


FORK = mp.get_context("forkserver")


def warm_up() -> None:
    """Start the forkserver now: its first start imports the package (about 15 s on
    the shared folder) in the background; later children start in about 0.04 s."""
    FORK.set_forkserver_preload(["ai_semi.job"])
    forkserver.ensure_running()


class SourceProcess(Source):
    """Runs another Source in a child process, so its sealed parts stay there.

    The child comes from a forkserver (a single-threaded server forks it), since
    forking the multi-threaded parent directly can deadlock the child.

    Args:
        make: Builds the real source in the child; must pickle (a class or a
            ``functools.partial``, not a closure).
    """

    name = "source_process"

    def __init__(self, make: Callable[[], Source]) -> None:
        warm_up()
        self._conn, child = FORK.Pipe()
        self._proc = FORK.Process(target=_serve, args=(child, make), daemon=True)
        self._proc.start()
        self.realtime = self._call("realtime")

    def _call(self, name: str, *args: Any) -> Any:
        if not self._proc.is_alive():
            raise RuntimeError(f"source process died (exit code {self._proc.exitcode})")
        self._conn.send((name, args))
        status, value = self._conn.recv()
        if status == "error":
            raise RuntimeError(f"source process: {name}: {value}")
        return value

    def now_h(self) -> float:
        return self._call("now_h")

    @property
    def horizon_h(self) -> float:
        return self._call("horizon_h")

    def entities(self) -> list[dict[str, Any]]:
        return self._call("entities")

    def advance(self, dt_h: float) -> list[Row]:
        return self._call("advance", dt_h)

    def act(self, action: Action) -> None:
        self._call("act", action)

    def finish(self, folder: str) -> dict[str, Any] | None:
        out = self._call("finish", folder)
        self.close()
        return out

    def save(self, path: str) -> None:
        """The child pickles its line to ``path``; the parent never sees it."""
        self._call("save", path)

    def close(self) -> None:
        """End the child (an arm stopped at a day save never finishes its line)."""
        self._conn.send(("close", ()))
        self._proc.join(timeout=30)
