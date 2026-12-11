"""Fixed released tables for the WM2 tests (built once by ``make_fixtures.py`` from
the archived simulator), so the tests run no simulator. They are large, so they live
in ``lfs/`` with Git LFS, in a single folder; a test that needs them skips where they
aren't, or are only LFS pointers."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from ai_semi.config import ROOT
from wm2.tables import COLUMNS, SENSOR_INPUT_SUFFIX, Released

FIXTURES = ROOT / "lfs" / "wm2_fixtures"
POINTER = b"version https://git-lfs"  # what a clone without Git LFS holds instead
GET = "Git LFS data: install Git LFS, then git lfs pull (README)"


def unreadable(path: Path) -> str:
    """Why a fixture file, or every file in a folder, can't be read ("" if it can)."""
    files = sorted(path.iterdir()) if path.is_dir() else [path]
    if not files or not all(f.is_file() for f in files):
        return f"no {path.name}: {GET}"
    for file in files:
        with file.open("rb") as handle:
            if handle.read(len(POINTER)) == POINTER:
                return f"{path.name} is a Git LFS pointer: {GET}"
    return ""


def missing(seed: int, scenario: str, days: int) -> str:
    """Why an episode's tables can't be read ("" when they can)."""
    return unreadable(FIXTURES / f"{seed}_{scenario}_{days}d")


@functools.cache
def _episode(seed: int, scenario: str, days: int) -> Released:
    return Released.from_parquet(FIXTURES / f"{seed}_{scenario}_{days}d")


def episode(seed: int, scenario: str, days: int) -> Released:
    """One fixture episode's released tables (a fresh view each call); the calling
    test skips where they aren't (a fresh clone)."""
    if why := missing(seed, scenario, days):
        pytest.skip(why)
    return Released(dict(_episode(seed, scenario, days).tables))


@functools.cache
def configs() -> dict[str, Any]:
    """The archived configs' values the tests used: ``sim_spec``, ``sim_products``,
    ``pools`` (seeds.toml) and ``wm_pool`` (world_model.toml)."""
    if why := unreadable(FIXTURES / "configs.json"):
        pytest.skip(why)
    return json.loads((FIXTURES / "configs.json").read_text())


def contract_only(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Only the columns :data:`wm2.tables.COLUMNS` promises WM2 needs."""
    out = {}
    for source, frame in tables.items():
        keep = [c for c in frame.columns if c in COLUMNS.get(source, ())]
        if source == "sensor":
            keep += [c for c in frame.columns if c.endswith(SENSOR_INPUT_SUFFIX)]
        out[source] = frame[keep]
    return out
