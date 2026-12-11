"""The project's required tests: (a) no look-ahead, (b) seeds reproduce, (c) splits by
lot or chamber, (d) method code cannot reach the sealed fault plan."""

from __future__ import annotations

import ast
from functools import partial

import numpy as np
import pandas as pd
import pytest

from ai_semi.config import ROOT, load
from ai_semi.context import EventLog, RunContext
from ai_semi.engineer import Engineer
from ai_semi.fab.line import FabLine
from ai_semi.fab.process import Scheduled, SourceProcess
from ai_semi.methods.checker import Checker, Hypothesis
from ai_semi.methods.helpers import lot_time
from ai_semi.methods.spc import SPC
from ai_semi.orchestrator import Orchestrator
from ai_semi.rankers import ThroughputRanker
from ai_semi.released import ReleasedTables
from ai_semi.types import Row

PACKAGE = ROOT / "src" / "ai_semi"
# Code that runs inside a method's view of the fab (never the fab or the scorer).
METHOD_SIDE = [
    "methods",
    "rankers.py",
    "orchestrator.py",
    "engineer.py",
    "released.py",
    "context.py",
    "interfaces.py",
    "types.py",
    "agents",
    "mask.py",
    "traces.py",
    "wm2_ranker.py",
]
SEALED = ("ai_semi.fab", "ai_semi.scoring", "ai_semi.job", "ai_semi.registry")


def test_a_rows_never_known_after_now(make_fab):
    fab = make_fab(days=2.0)
    while fab.now_h() < fab.horizon_h:
        rows = fab.advance(0.7)
        assert all(r.known_at_h <= fab.now_h() + 1e-9 for r in rows)


def test_a_method_sees_only_rows_known_by_its_step(make_fab):
    class Recorder(SPC):
        def step(self, now_h, rows):
            assert all(r.known_at_h <= now_h + 1e-9 for r in rows)
            return super().step(now_h, rows)

    cfg = load("run")
    loop_cfg = cfg["orchestrator"] | {
        "wafer_cost_usd": 1000.0,
        "tool_hour_cost_usd": 300.0,
    }
    Orchestrator(
        make_fab(days=2.0),
        Recorder(load("methods")),
        ThroughputRanker(cfg["ranker"]),
        Engineer(cfg["engineer"]),
        RunContext("spc", None, EventLog()),
        loop_cfg,
    ).run()


def test_a_released_view_hides_later_rows(fab_rows):
    tables = ReleasedTables()
    for rows in fab_rows:
        tables.add(rows)
    view = tables.cut(30.0)
    assert view.now_h() <= 30.0 and len(view.table("sensor")) < len(
        tables.table("sensor")
    )
    with pytest.raises(ValueError):
        view.add([r for rows in fab_rows[40:] for r in rows])


def test_a_depth_resid_unchanged_by_later_rows_same_day(fab_rows):
    tables = ReleasedTables()
    for rows in fab_rows:
        tables.add(rows)
    early, later = tables.cut(60.0).depth(), tables.cut(70.0).depth()
    shared = later[later["known_at_h"] <= 60.0]
    assert len(early) == len(shared) > 0
    assert early["depth_resid"].to_numpy() == pytest.approx(
        shared["depth_resid"].to_numpy()
    )


def test_a_depth_resid_never_extrapolates_the_clean_cycle_fit(make_fab):
    # GPU MVP run A: T7C7D-B's day-2 fit spans 10-42 h since clean; at 52-66 h the
    # quadratic gave residuals of -0.15 to -0.38 on normal readings, so SPC alarmed
    # (z -14.7) and held the chamber 20 h before its fault started.
    tables = ReleasedTables()
    tables.add(make_fab(830416, days=21.0).advance(70.0))
    depth = tables.cut(69.0).depth()
    late = depth[(depth["chamber_id"] == "T7C7D-chamber-B") & (depth["end_h"] > 50.0)]
    assert len(late) >= 4 and late["depth_dev"].abs().max() < 0.05
    assert late["depth_resid"].abs().max() < 0.1


def test_b_same_seed_same_rows_other_seed_differs(make_fab):
    def rows(seed):
        fab = make_fab(seed=seed, days=1.5)
        return [(r.source, r.known_at_h, r.values) for r in fab.advance(36.0)]

    assert rows(11) == rows(11)
    assert rows(11) != rows(12)


def test_c_windows_never_split_a_lot_and_checks_use_only_later_lots():
    # 5-row lots starting every 3 h, so lots straddle every window edge
    rows = [
        {"lot_id": f"L{i}", "known_at_h": 3.0 * i + j, "chamber_id": "C1", "v": 1.0}
        for i in range(40)
        for j in range(5)
    ]
    frame = pd.DataFrame(rows)
    side = np.digitize(lot_time(frame), [0.0, 10.0, 20.0, 50.0, 70.0])
    assert frame.assign(side=side).groupby("lot_id")["side"].nunique().max() == 1
    cfg = load("methods")["checker"] | {"window_h": 10.0, "min_n": 1}
    tables = ReleasedTables()
    tables.add([Row("sensor", r["known_at_h"], r) for r in rows])
    checker = Checker(cfg)
    hyp = Hypothesis("sensor", "v", "etch_chamber", "chamber_id", "C1", 1, 30.0)
    claim = checker.register(hyp, tables, 41.0, lambda *a, **k: None)
    checker.evaluate(tables, 125.0, 0.05, lambda *a, **k: None)
    starts = [w["window_start_h"] for w in claim.windows]
    ends = [w["window_end_h"] for w in claim.windows]
    assert starts[0] == claim.registered_h and starts[1:] == ends[:-1]
    seen = set(frame["lot_id"][lot_time(frame) < claim.registered_h])
    later = set(frame["lot_id"][lot_time(frame) >= claim.registered_h])
    assert seen.isdisjoint(later)


def test_d_method_side_never_imports_fab_or_truth():
    files = [
        p
        for item in METHOD_SIDE
        for p in (
            [PACKAGE / item] if item.endswith(".py") else (PACKAGE / item).rglob("*.py")
        )
    ]
    for path in files:
        tree = ast.parse(path.read_text())
        names = [
            n.module
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.module
        ]
        names += [
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
        ]
        bad = [n for n in names if n.startswith(SEALED)]
        assert not bad, f"{path.name} imports {bad}"


def test_d_source_process_keeps_the_plan_in_the_child(tables, tmp_path):
    cfg = load("fab")
    make = partial(
        FabLine,
        cfg,
        tables,
        7,
        "single_bad_chamber",
        Scheduled(cfg["maintenance"]),
        1.0,
    )
    source = SourceProcess(make)
    source.advance(5.0)
    assert not hasattr(source, "plan") and not hasattr(source, "maker")
    with pytest.raises(RuntimeError):
        source._call("plan")
    source.finish(str(tmp_path))


def test_a_released_values_were_measured_by_their_known_time(make_fab):
    # Wafers stamped hours ahead must not reach a method early
    fab, checked = make_fab(days=3.0), 0
    while fab.now_h() < fab.horizon_h:
        for r in fab.advance(0.7):
            assert r.known_at_h <= min(fab.now_h(), fab.horizon_h) + 1e-9
            times = {k: v for k, v in r.values.items() if k.endswith("_h")}
            if r.source == "maintenance":
                times.pop("end_h")  # a hold's or repair's planned end
            assert all(v <= r.known_at_h + 1e-9 for v in times.values()), r
            checked += len(times)
    assert checked and fab.advance(24.0) == []  # nothing past the horizon
