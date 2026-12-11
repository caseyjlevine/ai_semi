"""Shared fixtures: the dataset tables, a short fab, and a child-process runner."""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable
from typing import Any

import pytest

from ai_semi import config
from ai_semi.config import load
from ai_semi.fab.line import FabLine
from ai_semi.fab.process import Scheduled
from ai_semi.job import load_tables

SEED = 5001  # a seed whose first fault starts on day 3


def pytest_collection_modifyitems(items: list) -> None:
    """Smoke runs go last."""
    items.sort(key=lambda item: item.get_closest_marker("smoke") is not None)


@pytest.fixture(autouse=True)
def temp_results_roots(request, tmp_path_factory, monkeypatch) -> None:
    """No test finds a real run by its id (a match would be reused, and the test pass
    without running): the results roots are temp folders. A test
    that reads recorded runs on purpose is marked ``real_results``."""
    if request.node.get_closest_marker("real_results"):
        return
    root = tmp_path_factory.mktemp("results_roots")
    monkeypatch.setattr(config, "RESULTS_DIR", root / "results")
    monkeypatch.setattr(config, "EARLIER_RESULTS", (root / "earlier",))
    # Forked arms import config afresh in the forkserver, which keeps the environment
    # it started with: their RESULTS_DIR (the LLM cache's root) is a temp folder too
    monkeypatch.setenv("AI_SEMI_RESULTS", str(root / "results"))


@pytest.fixture(scope="session")
def tables() -> dict[str, Any]:
    return load_tables(load("adapters"))


@pytest.fixture
def fab_cfg() -> dict[str, Any]:
    return load("fab")


@pytest.fixture
def make_fab(tables, fab_cfg) -> Callable[..., FabLine]:
    def make(
        seed: int = SEED,
        scenario: str = "single_bad_chamber",
        days: float = 3.0,
        cfg: dict | None = None,
    ) -> FabLine:
        cfg = cfg or fab_cfg
        return FabLine(cfg, tables, seed, scenario, Scheduled(cfg["maintenance"]), days)

    return make


@pytest.fixture(scope="session")
def fab_rows(tables) -> list:
    """Every row of a 3-day fab, hour by hour (list of lists)."""
    cfg = load("fab")
    fab = FabLine(
        cfg, tables, SEED, "single_bad_chamber", Scheduled(cfg["maintenance"]), 3.0
    )
    out = []
    while fab.now_h() < fab.horizon_h:
        out.append(fab.advance(1.0))
    return out


def _child(conn, fn: Callable, args: tuple) -> None:
    try:
        conn.send(("ok", fn(*args)))
    except Exception as err:  # reported to the test
        conn.send(("error", f"{type(err).__name__}: {err}"))


def _in_child(fn: Callable, *args: Any, timeout_s: float = 120.0) -> Any:
    """Call ``fn(*args)`` in a forked child; a crash or a hang fails only that test."""
    context = mp.get_context("fork")
    parent, child = context.Pipe(duplex=False)
    proc = context.Process(target=_child, args=(child, fn, args))
    proc.start()
    if not parent.poll(timeout_s):
        proc.kill()
        raise TimeoutError(f"{fn.__name__} took over {timeout_s} s")
    status, value = parent.recv()
    proc.join()
    if status == "error":
        raise AssertionError(f"{fn.__name__} failed in the child: {value}")
    return value


@pytest.fixture
def in_child() -> Callable[..., Any]:
    return _in_child
