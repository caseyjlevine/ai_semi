"""The explorer page: a new stamped build of the run viewer (``viz_adapt``) from job
ids, with this machine's results folders (``local.toml``) as run roots.

    viz_explorer.py --job ID [--job ID ...] [--label ID=TEXT ...]
    viz_explorer.py --add ID   # scripts/run_jobs.py, when a run finishes

Pages go to ``<shared results>/viz/explorer/<UTC stamp>_<code hash>/``; ``LATEST.txt``
names the newest. ``--root``, ``--out`` and ``--meanings`` override the defaults.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE.parent / "src"), str(HERE)) if p not in sys.path]

from viz_adapt import _lookup_meaning  # noqa: E402
from viz_adapt import main as build  # noqa: E402

from ai_semi import config  # noqa: E402

MEANINGS = HERE / "viz_input_meanings.json"


def with_defaults(argv: Sequence[str]) -> list[str]:
    """``argv`` plus each of ``--root``, ``--out`` and ``--meanings`` it lacks.

    Args:
        argv: Command-line arguments for ``viz_adapt.main``.

    Returns:
        The arguments with this machine's run roots (the results folder, then each
        earlier one), the shared folder's ``viz/explorer`` and the meanings file.
    """
    args = list(argv)

    def given(flag: str) -> bool:
        return any(a == flag or a.startswith(f"{flag}=") for a in args)

    if not given("--root"):
        for root in (config.RESULTS_DIR, *config.EARLIER_RESULTS):
            args += ["--root", str(root)]
    if not given("--out"):
        shared = (*config.EARLIER_RESULTS, config.RESULTS_DIR)[0]
        args += ["--out", str(shared / "viz" / "explorer")]
    if not given("--meanings"):
        args += ["--meanings", str(MEANINGS)]
    return args


def input_meanings(
    runs: list[dict[str, Any]], meanings: dict[str, Any]
) -> dict[str, dict[str, str]]:
    """Every run input's explanation, by config file and key (checked by
    ``tests/test_job.py`` for each new setting).

    Args:
        runs: Run files, each with ``inputs``: groups with a ``title`` (the config
            file) and ``fields`` (``key``, optional ``description``).
        meanings: ``viz_input_meanings.json``.

    Returns:
        ``{config file: {key: explanation}}`` for each input with no description of
        its own.

    Raises:
        ValueError: An input has no description in its run file and none here.
    """
    out: dict[str, dict[str, str]] = {}
    missing = []
    for doc in runs:
        for group in doc.get("inputs") or []:
            for field in group.get("fields") or []:
                if field.get("description"):
                    continue
                text = _lookup_meaning(meanings, group["title"], field["key"])
                if text is None:
                    missing.append(f"{group['title']} {field['key']}")
                else:
                    out.setdefault(group["title"], {})[field["key"]] = text
    if missing:
        raise ValueError(f"inputs with no explanation in {MEANINGS.name}: {missing}")
    return out


if __name__ == "__main__":
    raise SystemExit(build(with_defaults(sys.argv[1:])))
