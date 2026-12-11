"""WM2's public API, in small tests, each of one small part, that share one child
process. The child loads torch once per session; a segfault or abort inside WM2 fails
the test that made the call, with its signal and the child's fault traceback, instead
of taking the test run down."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from wm2_fixtures import missing

from wm2 import check_tables

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[1]  # the folder holding wm2/
KINDS = ["none", "hold", "reroute", "wet_clean", "inspect_repair"]
PATHS = ["flow", "depth_head", "fail_head"]
# Each loads torch in a child: 70-110 s on the shared folder (a test over about
# 30 s stays out of the fast suite).
pytestmark = pytest.mark.slow


class Worker:
    """The WM2 child (``api_worker.py``): one JSON request and reply per call."""

    def __init__(self, stderr_path: Path) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(PACKAGE_ROOT), str(HERE), env.get("PYTHONPATH", "")]
        )
        self.stderr_path = stderr_path
        self.stderr = stderr_path.open("w")
        self.process = subprocess.Popen(
            [sys.executable, "-X", "faulthandler", str(HERE / "api_worker.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
            text=True, env=env, cwd=HERE,
        )  # fmt: skip
        self._reply()  # the ready line: torch and the fixture loaded

    def _reply(self) -> object:
        line = self.process.stdout.readline()
        if not line:
            code = self.process.wait(timeout=60)
            self.stderr.flush()
            tail = self.stderr_path.read_text()[-4000:]
            if code < 0:
                pytest.fail(f"WM2 died of {signal.Signals(-code).name}:\n{tail}")
            pytest.fail(f"the WM2 child exited with code {code}:\n{tail}")
        reply = json.loads(line)
        if "error" in reply:
            pytest.fail(f"WM2 raised in the child:\n{reply['error']}")
        return reply.get("ok")

    def call(self, name: str, **args) -> object:
        if self.process.poll() is not None:
            pytest.fail(f"the WM2 child is gone (exit {self.process.returncode})")
        self.process.stdin.write(json.dumps({"call": name, "args": args}) + "\n")
        self.process.stdin.flush()
        return self._reply()

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.stdin.close()
            self.process.wait(timeout=60)
        self.stderr.close()


@pytest.fixture(scope="session")
def wm2(tmp_path_factory):
    if why := missing(7311, "single_bad_chamber", 21):  # the child's episode
        pytest.skip(why)
    worker = Worker(tmp_path_factory.mktemp("wm2_child") / "stderr.txt")
    yield worker
    worker.close()


@pytest.fixture(scope="session")
def fitted(wm2):
    return wm2.call("fit", times=[24.0, 48.0, 72.0, 96.0])


def test_fit_is_first_due_at_48_h_then_daily(fitted):
    assert fitted["refits"] == [None, "fitted", "fitted", "fitted"]


def test_fitted_only_from_the_first_fit_on(fitted):
    before, at_100_h, at_24_h = fitted["fitted"]
    assert (before, at_100_h, at_24_h) == (False, True, False)


@pytest.mark.parametrize("path", PATHS)
def test_predictions_are_finite_and_at_risk_never_negative(wm2, fitted, path):
    out = wm2.call("predict", path=path, kinds=KINDS)
    assert all(math.isfinite(v) for v in out.values())
    assert all(v >= 0.0 for k, v in out.items() if k.endswith("_at_risk"))


@pytest.mark.parametrize("path", PATHS)
def test_a_scanner_gets_no_effect(wm2, fitted, path):
    out = wm2.call("predict", path=path, kinds=KINDS)
    assert all(v == 0.0 for k, v in out.items() if k.startswith("scanner"))


def test_the_fail_head_predicts_wafers_lost_on_both_entity_types(wm2, fitted):
    out = wm2.call("predict", path="fail_head", kinds=["none"])
    assert out["chamber_none"] > 0 and out["dep_tool_none"] > 0


def test_a_missing_column_is_named():
    check_tables({"sort": pd.DataFrame()})  # not released yet: fine
    with pytest.raises(ValueError, match="mean_um"):
        check_tables({"metrology": pd.DataFrame({"kind": ["film"], "lot_id": ["L1"]})})
