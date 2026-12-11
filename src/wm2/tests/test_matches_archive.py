"""Standalone WM2 = archived WM2 (only its ties to the old code changed).

Each side runs in its own child process on the same fixed input
(``regression_child.py``): the archived WM2 with only the archive's ``src`` on the
path, the standalone one with only this package. Every output must match: the fit
log and switch, references, scaler and trained weights, the line snapshot, every
intervention prediction down each path, the flow heuristic and the lot predictors.
"""

from __future__ import annotations

import os
import pickle
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from wm2_fixtures import FIXTURES, missing

from ai_semi.config import ARCHIVE_DIR  # local.toml's archive (README: else skipped)

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[1]
ARCHIVE_SRC = ARCHIVE_DIR / "v5_code_53f8d3ac30a2" / "src" if ARCHIVE_DIR else None
EPISODE = "7311_single_bad_chamber_21d"  # regression_child.py's input
NO_FIXTURE = missing(7311, "single_bad_chamber", 21)
RTOL, ATOL = 1e-6, 1e-9
# Each loads torch in a child: 70-110 s on the shared folder (a test over about
# 30 s stays out of the fast suite).
pytestmark = pytest.mark.slow


def _run(side: str, path: str, out: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = path
    done = subprocess.run(
        [sys.executable, "-X", "faulthandler", str(HERE / "regression_child.py"),
         side, str(out), str(FIXTURES / EPISODE)],
        capture_output=True, text=True, timeout=900, env=env, cwd=HERE,
    )  # fmt: skip
    if done.returncode < 0:
        name = signal.Signals(-done.returncode).name
        pytest.fail(f"{side} WM2 died of {name}:\n{done.stderr[-4000:]}")
    assert done.returncode == 0, f"{side}:\n{done.stderr[-4000:]}"
    with out.open("rb") as handle:
        return pickle.load(handle)


def _same(old, new, where: str = "") -> None:
    if isinstance(old, dict):
        assert set(old) == set(new), where
        for key in old:
            _same(old[key], new[key], f"{where}/{key}")
    elif isinstance(old, list | tuple):
        assert len(old) == len(new), where
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            _same(a, b, f"{where}[{i}]")
    elif isinstance(old, pd.DataFrame | pd.Series):
        pd.testing.assert_frame_equal(
            pd.DataFrame(old), pd.DataFrame(new), rtol=RTOL, atol=ATOL, obj=where
        )
    elif isinstance(old, np.ndarray | float | int | np.floating | np.integer):
        np.testing.assert_allclose(
            new, old, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=where
        )
    else:
        assert old == new, where


@pytest.mark.skipif(
    ARCHIVE_SRC is None or not ARCHIVE_SRC.exists(), reason="no archive in local.toml"
)
@pytest.mark.skipif(bool(NO_FIXTURE), reason=NO_FIXTURE or "fixture present")
def test_the_standalone_wm2_predicts_what_the_archived_one_did(tmp_path):
    old = _run("old", str(ARCHIVE_SRC), tmp_path / "old.pkl")
    new = _run("new", f"{PACKAGE_ROOT}{os.pathsep}{HERE}", tmp_path / "new.pkl")
    assert old["log"][-1]["status"] == "fitted"
    assert any(row["using_model"] for row in old["switch"])
    _same(old, new)
    # The comparison is not vacuous: real fits and nonzero predictions.
    assert any(np.abs(old["members"][0][k]).sum() > 0 for k in old["members"][0])
    lost = [p["wafers_lost"] for p in old["interventions"]["fail_head"]]
    assert max(lost) > 0
