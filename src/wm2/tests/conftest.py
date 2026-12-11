"""The ``serial`` marker, as the old suite had it, and ``slow`` (WM2's own
tests)."""

from __future__ import annotations

import os

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "serial: a timing test that runs alone; skipped inside xdist workers "
        "(run it with: pytest -m serial)",
    )
    config.addinivalue_line(
        "markers",
        "slow: over about 30 s (loads torch in a child); out of the fast suite "
        "(pytest -m 'not slow')",
    )


def pytest_collection_modifyitems(config, items):
    """Serial tests skip inside xdist workers, where the load can trip their timing."""
    if not os.environ.get("PYTEST_XDIST_WORKER"):
        return
    skip = pytest.mark.skip(reason="serial timing test; run alone: pytest -m serial")
    for item in items:
        if item.get_closest_marker("serial"):
            item.add_marker(skip)
