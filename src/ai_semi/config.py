"""Paths and config files (one small TOML file per area under ``configs/``)."""

from __future__ import annotations

import copy
import functools
import hashlib
import os
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # the repo
CONFIG_DIR = ROOT / "configs"
# This machine's paths (README "Data"): read-only inputs, earlier results, the archive
LOCAL_DEFAULTS = {
    "data": "data",
    "course": "data/course",
    "earlier_results": [],
    "archive": "",
    "results": "results",  # where new results go (this VM's own disk)
    "colab_cli": "",  # the Colab CLI, for gpu_fit's start; "" = the default
}


def local(root: Path) -> dict[str, Any]:
    """Paths from ``<root>/local.toml`` (untracked); a key it lacks keeps its default
    inside the repo. Relative paths are from ``root``; an empty one is None.

    Raises:
        ValueError: The file has a key that isn't in ``LOCAL_DEFAULTS``.
    """
    file = root / "local.toml"
    given = tomllib.loads(file.read_text()) if file.exists() else {}
    if unknown := sorted(set(given) - set(LOCAL_DEFAULTS)):
        raise ValueError(f"{file}: unknown {unknown}; known {sorted(LOCAL_DEFAULTS)}")
    out = {}
    for key, value in (LOCAL_DEFAULTS | given).items():
        paths = [root / p for p in value] if isinstance(value, list) else None
        out[key] = paths if paths is not None else (root / value if value else None)
    return out


LOCAL = local(ROOT)
DATA_DIR = LOCAL["data"]  # read-only inputs
FITTED_DIR = DATA_DIR / "fitted"
COURSE_DIR = LOCAL["course"]  # the course site's notebooks folder
ARCHIVE_DIR = LOCAL["archive"]  # earlier code, for the WM2 regression test only
RESULTS_DIR = Path(os.environ.get("AI_SEMI_RESULTS", LOCAL["results"]))
EARLIER_RESULTS = tuple(LOCAL["earlier_results"])  # read; the first gets moved runs


def find(
    relative: str | Path, results: Path | None = None, missing_ok: bool = False
) -> Path:
    """The first existing ``relative`` under ``results`` (default ``RESULTS_DIR``),
    then under each earlier results folder in order (for example ``runs/<job_id>``);
    with ``missing_ok``, the path under ``results`` when it is in none.

    Raises:
        FileNotFoundError: It is in none of them (and not ``missing_ok``).
    """
    roots = (results or RESULTS_DIR, *EARLIER_RESULTS)
    for root in roots:
        if (root / relative).exists():
            return root / relative
    if missing_ok:
        return roots[0] / relative
    roots = [str(r) for r in roots]
    raise FileNotFoundError(f"{relative} is in none of {roots}")


def load(name: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read ``configs/<name>.toml`` with ``overrides`` merged in recursively."""
    with (CONFIG_DIR / f"{name}.toml").open("rb") as handle:
        return merge(tomllib.load(handle), overrides or {})


def merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return ``base`` with ``overrides`` merged in recursively (inputs unchanged)."""
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def fitted(stem: str, filename: str) -> Path:
    """Latest version of a fitted file: ``data/fitted/<stem>/<LATEST>/<filename>``."""
    folder = FITTED_DIR / stem
    return folder / (folder / "LATEST.txt").read_text().strip() / filename


def keyed(seed: int, *keys: Any) -> np.random.Generator:
    """Philox generator for ``(seed, *keys)``: the same keys give the same draws, so
    paired arms stay paired and an intervention changes only what it touches."""
    words = [int(seed) & 0xFFFFFFFF]
    for key in keys:
        if isinstance(key, int) and key >= 0:
            words.append(key & 0xFFFFFFFF)
        else:
            digest = hashlib.blake2b(repr(key).encode(), digest_size=4).digest()
            words.append(int.from_bytes(digest, "little"))
    return np.random.Generator(np.random.Philox(np.random.SeedSequence(words)))


@functools.cache
def code_version() -> str:
    """Short hash of the code and the role texts (provenance; once per process)."""
    digest = hashlib.blake2b(digest_size=6)
    paths = [
        *(ROOT / "src").glob("ai_semi/**/*.py"),
        *(ROOT / "src").glob("wm2/**/*.py"),
    ]
    for path in sorted(paths + list((ROOT / "configs" / "roles").glob("*.md"))):
        digest.update(path.read_bytes())
    return digest.hexdigest()
