"""Tests for the ``viz_bundle/1`` viewer and its ``ai_semi`` adapter.

Synthetic runs are written to a temporary folder, so every check runs anywhere. Real
runs are checked against their own ``score.json`` only when ``VIZ_RUN_ROOTS`` names
the run roots (``os.pathsep``-separated); ``VIZ_TEST_RUNS`` (comma-separated ids)
narrows them. The page's script is run in Node (found on ``PATH``) with a fake DOM.
"""

from __future__ import annotations

import ast
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))

import viz_adapt as adapt  # noqa: E402
import viz_build as build_viewer  # noqa: E402
import viz_schema as schema  # noqa: E402

FORBIDDEN_IMPORTS = frozenset({"ai_semi", "wm2"})
DOMAIN_WORDS = ("etcher", "litho", "skeptic", "orchestrator", "fdc", "ewma", "ai_semi")
CHECKER = {
    "start_alpha": 0.05,
    "kappa": 0.5,
    "window_h": 24.0,
    "expire_h": 120.0,
    "max_open_h": 336.0,
}
ARMS = ["status_quo", "human", "agents", "solo"]
LABEL_ARM = {v: k for k, v in adapt.ARM_LABELS.items()} | {"solo": "solo"}
E1, E2 = "E1-chamber-A", "E2-chamber-B"


def _ev(t_h: float, arm: str, event: str, **data: Any) -> dict[str, Any]:
    return {"t_h": t_h, "arm": arm, "kind": event, "data": data}


def _win(eid: str, onset: float, start: float, stop: float, n: int) -> dict:
    return {
        "entity_ids": [eid],
        "onset_h": onset,
        "first_hit_h": start,
        "start_h": start,
        "stop_h": stop,
        "stop_kind": "inspection",
        "counted": n,
        "count_kind": "wafer",
    }


def _score() -> dict[str, Any]:
    def arm(n: int, found: bool, wrong: int, false: int, saving: dict) -> dict:
        return {
            "wafers": [n],
            "detected": [found],
            "ended_early": [False],
            "windows": [_win(E1, 4.0, 5.0, 5.0 + n / 10, n)],
            "lost_t_h": [5.0 + k / 10 for k in range(n)],
            "wrong_inspections": wrong,
            "false_leads": false,
            "saving": saving,
        }

    cost = {"low": 5e4, "high": 6e4}
    grid = {"low": {"1000": 4e5, "17000": 7e6}, "high": {"1000": -1e6, "17000": -2e7}}
    priced = {"cost": cost, "grid": grid, "first_faults": 3e4}
    return {
        "status_quo": arm(50, False, 0, 0, {"reference": True, "cost": cost}),
        "human": arm(
            20,
            True,
            3,
            4,
            priced | {"saved": {"low": 4e5, "high": -1e6}, "unearned": {}},
        ),
        "agents": arm(
            50,
            False,
            1,
            2,
            priced
            | {
                "saved": {"low": 400.0, "high": -230000.0},
                "unearned": {"not_detected": 34000.0},
            },
        ),
        "solo": arm(50, False, 0, 0, {"priced": False, "why": "no reference arm"}),
    }


def _record() -> list[dict[str, Any]]:
    kappa = {"key": "checker.kappa", "value": 0.5, "default": 0.5, "changed": False}
    expire = {"key": "checker.expire_h", "value": 120.0, "default": 96.0}
    return [
        {
            "id": "methods",
            "title": "methods.toml",
            "fields": [kappa, expire | {"changed": True}],
        }
    ]


def _write_export(
    folder: Path,
    run_id: str,
    events: list[dict],
    *,
    score: dict | None = None,
    continued_from: str | None = None,
    t0: float = 0.0,
    model_claims: dict | None = None,
) -> Path:
    folder.mkdir(parents=True)
    meta = {
        "run_id": run_id,
        "arms": ARMS,
        "scenario": "single_bad_chamber",
        "seed": 7,
        "days": 2,
        "count_from_h": t0,
        "continued_from": continued_from,
        "code_version": "abc123def456",
    }
    rows = [
        {"t_h": t0 + k, "values": {"depth_resid": 0.1 * k, "chamber_id": E1}}
        for k in range(10)
    ]
    doc = {
        "schema": "explorer_run/2",
        "meta": meta,
        "events": events,
        "score": score,
        "truth": {"arm": "status_quo", "mix_switch_h": [t0 + 30.0]},
        "money_note": {"wafer_cost_usd": 1000.0},
        "inputs": _record(),
        "data_samples": {E1: {"metrology": rows}},
        "model_claims": model_claims,
        "entities": [
            {"id": E1, "kind": "etch_chamber"},
            {"id": E2, "kind": "etch_chamber"},
        ],
    }
    (folder / "explorer_run.json").write_text(json.dumps(doc))
    config = {
        "methods": {"checker": CHECKER},
        "fab": {"maintenance": {"wet_clean_duration_h": 6.0, "repair_duration_h": 8.0}},
    }
    prov = {"job_id": run_id, "config": config, "code_version": "abc123def456"}
    (folder / "provenance.json").write_text(json.dumps(prov))
    return folder


def _claim(t_h: float, cid: int, role: str, eid: str, words: str, model: Any) -> dict:
    return _ev(
        t_h,
        "agents",
        "claim",
        claim_id=cid,
        role=role,
        entity_id=eid,
        words=words,
        null_n=30,
        model=model,
    )


def _check(t_h: float, a: float, e_value: float, null_n: int) -> dict:
    return _ev(
        t_h,
        "agents",
        "check",
        claim_id=1,
        window_start_h=a,
        window_end_h=a + 24.0,
        e_value=e_value,
        threshold=20.0,
        null_n=null_n,
        decision="open",
        z=1.0,
    )


WORDS = f"depth_resid up on {E1} since 2.0 h"
LEARNED = {"kind": "learned", "class": "GradientBoostingRegressor", "gpu": True}


def _events_a(home: Path) -> list[dict]:
    trace = f'File "{home}/x.py", line 1\nFile "/mnt/hgfs/share/y.py"'
    return [
        _ev(0.0, "agents", "start", entities=[{"id": E1}, {"id": E2}]),
        _ev(
            1.0,
            "agents",
            "step",
            rows={"metrology": 5, "trace_stats": 2},
            maintenance=[{"entity_id": E1, "kind": "wet_clean", "t_h": 1.0}],
        ),
        _ev(9.5, "agents", "gpu_fit", ok=True, gpu="NVIDIA L4", wall_s=3.2),
        _claim(10.0, 1, "test", E1, WORDS, LEARNED),
        _claim(11.0, 2, "search", E2, "x", {"kind": "statistic"}),
        _claim(12.0, 3, "test", E2, "y", True),
        _claim(13.0, 4, "monitor:1", E1, "z", LEARNED),
        _check(34.0, 10.0, 3.0, 31),
        _ev(20.0, "agents", "request", request_id=7, kind="inspect", entity_id=E1),
        _ev(20.0, "agents", "inspection", request_id=7, entity_id=E1, done_h=22.0),
        _ev(22.0, "agents", "verdict", request_id=7, entity_id=E1, verdict="repaired"),
        _ev(25.0, "agents", "request", request_id=8, kind="inspect", entity_id=E2),
        _ev(25.0, "agents", "inspection", request_id=8, entity_id=E2, done_h=27.0),
        _ev(27.0, "agents", "verdict", request_id=8, verdict="no_fault_found"),
        _ev(28.0, "agents", "action", kind="hold", entity_id=E2, until_h=30.0),
        _ev(29.0, "agents", "mystery_kind", value=float("nan")),
        _ev(29.5, "agents", "error", tool="run_python", traceback=trace),
        _ev(30.0, "human", "verdict", request_id=1, entity_id=E1, verdict="repaired"),
    ]


@pytest.fixture()
def runs_root(tmp_path: Path) -> Path:
    """Run A (scored) and run B (continues A, one claim carried from A)."""
    root = tmp_path / "runs"
    _write_export(root / "runA", "runA", _events_a(tmp_path), score=_score())
    carried = _claim(48.0, 1, "test", E1, WORDS, LEARNED)
    carried["data"]["carried"] = True
    _write_export(
        root / "runB",
        "runB",
        [carried, _check(58.0, 34.0, 5.0, 33)],
        score=_score(),
        continued_from="runA",
        t0=48.0,
    )
    return root


def _table(bundle: dict, table_id: str) -> dict:
    return next(t for t in bundle["tables"] if t["id"] == table_id)


def test_python_modules_forbidden_imports_none() -> None:
    for name in ("viz_schema.py", "viz_build.py", "viz_adapt.py"):
        tree = ast.parse((SCRIPTS / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(
                    a.name.split(".")[0] not in FORBIDDEN_IMPORTS for a in node.names
                )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in FORBIDDEN_IMPORTS


def test_viewer_layer_domain_words_none() -> None:
    for name in ("viz_schema.py", "viz_build.py", "viz_template.html"):
        text = (SCRIPTS / name).read_text().lower()
        assert not [w for w in DOMAIN_WORDS if w in text], name


def test_assert_not_sealed_sealed_segment_raises(tmp_path: Path) -> None:
    for seg in ("sealed", "sealed_faults", "sealed_plans"):
        with pytest.raises(PermissionError):
            adapt.assert_not_sealed(tmp_path / "run" / seg / "plan.json")
    assert adapt.assert_not_sealed(tmp_path / "run" / "events.jsonl")


def test_adapt_run_sealed_folder_never_opened(runs_root: Path) -> None:
    sealed = runs_root / "runA" / "agents" / "sealed"
    sealed.mkdir(parents=True)
    (sealed / "plan.json").write_text("{}")
    sealed.chmod(0)
    try:
        adapt.adapt_run(runs_root / "runA", roots=[runs_root])
    finally:
        sealed.chmod(0o755)


def test_scorecard_each_arm_matches_score(runs_root: Path) -> None:
    bundle = adapt.adapt_run(runs_root / "runA", roots=[runs_root])
    rows = {
        LABEL_ARM[r["cells"]["arm"]]: r for r in _table(bundle, "scorecard")["rows"]
    }
    score = _score()
    assert set(rows) == set(ARMS)
    for arm, row in rows.items():
        s, cells = score[arm], row["cells"]
        assert cells["caught"] == f"{sum(s['detected'])} / 1"
        assert cells["wafers"] == s["wafers"][0]
        assert cells["wrong"] == s["wrong_inspections"]
        assert cells["false_leads"] == s["false_leads"]
        assert cells["f0"].startswith(f"{s['wafers'][0]} ")
    assert rows["status_quo"]["cells"]["saved"] == "reference"
    assert rows["human"]["cells"]["saved"] == "−$1.00M to $0.40M"
    assert rows["agents"]["cells"]["saved"] == "−$0.23M to $0.00M · not detected"
    assert rows["solo"]["cells"]["saved"] == "not priced"
    assert "Not earned: not detected" in rows["agents"]["fields"]
    assert adapt.usd_range(402735.4, -1055507.7) == "−$1.06M to $0.40M"


def test_fault_bands_and_mix_switch_from_score(runs_root: Path) -> None:
    bundle = adapt.adapt_run(runs_root / "runA", roots=[runs_root])
    for arm in ARMS:
        band = next(s for s in bundle["spans"] if s["id"] == f"fault_{arm}_0_{E1}")
        assert math.isclose(band["start_h"], 5.0)
        assert band["tone"] == "fault" and band["style"] == "solid"
    assert [r["label"] for r in bundle["rules"]] == ["Mix switch"]
    kinds = {s["fields"]["kind"] for s in bundle["spans"]}
    assert {"inspection", "hold", "wet_clean", "counting", "armed"} <= kinds
    labels = {it["label"] for it in bundle["legend"]}
    assert {"Inspection", "Hold", "Wet clean", "Mix switch"} <= labels


def test_inputs_changed_flags_from_own_record(runs_root: Path) -> None:
    bundle = adapt.adapt_run(runs_root / "runA", roots=[runs_root])
    flags = {f["key"]: f["changed"] for g in bundle["inputs"] for f in g["fields"]}
    assert flags == {"checker.kappa": False, "checker.expire_h": True}


def test_verdict_repaired_fault_found_other_wrong(runs_root: Path) -> None:
    bundle = adapt.adapt_run(runs_root / "runA", roots=[runs_root])
    verdicts = [m for m in bundle["marks"] if m["category"] == "verdict"]
    by_eid = {(m["arm"], m["track_id"]): (m["tone"], m["label"]) for m in verdicts}
    assert by_eid[("agents", E1)] == ("good", "Fault found")
    assert by_eid[("agents", E2)] == ("wrong", "Wrong inspection")
    outcomes = [r["cells"]["outcome"] for r in _table(bundle, "leads_agents")["rows"]]
    assert sorted(outcomes) == ["Fault found", "Wrong inspection"]


def test_lead_dropped_leads_lane_closed_with_wait() -> None:
    ev = _ev(30.0, "human", "lead_dropped", entity_id=E1, stream="depth", waited_h=31.6)
    ev["source"] = "human"
    mark, bands = adapt._map_event_to_mark(0, ev, {}, {})
    lane_style = (mark["lane"], mark["shape"], mark["tone"], mark["actor"])
    assert lane_style == ("decisions", "chevron", "muted", "human") and not bands
    assert mark["label"] == "Lead dropped" and mark["track_id"] == E1
    assert (
        mark["summary"] == f"Lead on {E1} dropped after 32 h waiting for its engineer"
    )
    assert mark["fields"]["stream"] == "depth"


def test_model_claims_counted_by_kind_gpu_fit_not_a_model(runs_root: Path) -> None:
    bundle = adapt.adapt_run(runs_root / "runA", roots=[runs_root])
    counts = bundle["meta"]["model_claims"]
    assert counts["claims"] == 3
    assert counts["learned"] == {"GradientBoostingRegressor": 1}
    assert counts["statistic"] == 1 and counts["unknown"] == 1
    assert counts["fitted_on_gpu"] == 1
    fit = next(m for m in bundle["marks"] if m["category"] == "gpu_fit")
    assert fit["label"] == "GPU fit" and "model" not in fit["label"].lower()
    claim = next(m for m in bundle["marks"] if m["category"] == "claim")
    assert claim["label"] == "Model claim #1"
    kinds = {r["cells"]["kind"] for r in _table(bundle, "models_agents")["rows"]}
    assert kinds == {"learned", "statistic", "unknown (before task 050)"}


def test_model_claims_export_counts_used_when_present(tmp_path: Path) -> None:
    given = {"claims": 9, "learned": {"MLP": 9}, "statistic": 0, "unknown": 0}
    _write_export(tmp_path / "r", "r", [], score=_score(), model_claims=given)
    bundle = adapt.adapt_run(tmp_path / "r")
    assert bundle["meta"]["model_claims"]["learned"] == {"MLP": 9}


def test_carried_claim_real_hour_and_expiry(runs_root: Path) -> None:
    bundle = adapt.adapt_run(runs_root / "runB", roots=[runs_root])
    row = _table(bundle, "claims_agents")["rows"][0]["cells"]
    assert row["t_h"] == "10.0 (carried)"
    assert row["windows"] == 2
    # most = min(0.5·32^0.5, √20) = 2.83; 2.83^(120/24) ≥ 20, so the clock starts at
    # the first window (10 h): expires 10 + 120 = 130 h, not 48 + 120.
    assert row["expires"] == "130"
    carried = next(m for m in bundle["marks"] if m["category"] == "claim_carried")
    assert carried["routine"] and "10.0 h" in carried["summary"]
    assert bundle["meta"]["model_claims"]["claims"] == 0


def test_carried_claim_earlier_run_missing_no_made_up_hour(runs_root: Path) -> None:
    bundle = adapt.adapt_run(runs_root / "runB", roots=[])
    row = _table(bundle, "claims_agents")["rows"][0]["cells"]
    assert row["t_h"] == "earlier block" and row["expires"] == "–"


def test_claim_reach_matches_ledger_hand_case() -> None:
    windows = [{"a": 10.0, "thr": 20.0, "null_n": 31}]
    reach, bar, expires = adapt.claim_reach(windows, 10.0, 30, CHECKER)
    most = min(0.5 * 32**0.5, math.sqrt(20.0))
    assert bar == 20.0 and expires == 130.0
    assert math.isclose(reach, most**5)


def _live_run(folder: Path) -> Path:
    """A run still going: provenance, events with a cut last line, cut rows."""
    folder.mkdir(parents=True)
    job = {"arms": ["status_quo", "agents"], "days": 2, "seed": 3, "scenario": "s"}
    prov = {"job_id": folder.name, "count_from_h": 0.0, "config": {"run": {"job": job}}}
    (folder / "provenance.json").write_text(json.dumps(prov))
    events = [
        _ev(0.0, "agents", "start", entities=[{"id": E1, "kind": "etch_chamber"}]),
        _ev(1.0, "agents", "step", rows={"metrology": 3}),
    ]
    text = "".join(json.dumps(e) + "\n" for e in events) + '{"t_h": 2.0, "ar'
    (folder / "events.jsonl").write_text(text)
    rows = [
        {"arm": "agents", "source": "metrology", "known_at_h": k, "chamber_id": E1}
        for k in range(50)
    ]
    blob = gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode())
    (folder / "rows.jsonl.gz").write_bytes(blob[: len(blob) - 9])
    return folder


def test_live_run_status_and_tolerant_reads(tmp_path: Path) -> None:
    folder = _live_run(tmp_path / "runs" / "live1")
    bundle = adapt.adapt_run(folder)
    assert bundle["meta"]["status"] == "running" and not bundle["meta"]["scored"]
    assert [t["id"] for t in bundle["tables"]][0] == "scorecard_live"
    assert not [s for s in bundle["spans"] if s["tone"] == "fault"]
    assert bundle["samples"][E1]["metrology"]
    (folder / "stopped.json").write_text("{}")
    assert adapt.adapt_run(folder)["meta"]["status"] == "stopped"


def test_bundle_local_paths_scrubbed(runs_root: Path, tmp_path: Path) -> None:
    bundle = adapt.adapt_run(runs_root / "runA", roots=[runs_root, tmp_path])
    text = schema.to_strict_json(bundle)
    assert str(tmp_path) not in text and "/mnt/hgfs" not in text
    assert not build_viewer.LOCAL_PATH_RE.search(text)


def test_check_files_local_path_or_oversize_raises(monkeypatch) -> None:
    with pytest.raises(ValueError, match="local paths"):
        build_viewer.check_files({"a.json": '{"p": "/home/someone/x.py"}'})
    with pytest.raises(ValueError, match="local paths"):
        build_viewer.check_files({"a.json": "/srv/runs/x"}, guard_roots=["/srv/runs"])
    monkeypatch.setattr(build_viewer, "MAX_PAGE_BYTES", 10)
    with pytest.raises(ValueError, match="size limit"):
        build_viewer.check_files({"viewer_inline.html": "x" * 11})


def test_build_twice_new_folder_each_first_unchanged(runs_root: Path, tmp_path) -> None:
    bundle = adapt.adapt_run(runs_root / "runA", roots=[runs_root])
    out, now = tmp_path / "builds", datetime(2026, 11, 27, 12, 0, 0, tzinfo=UTC)
    out.mkdir()
    (out / "LATEST.txt").write_text("older_format_build\n")  # no manifest.json
    first = build_viewer.build_viewer_bundle_set([bundle], out, now=now)
    first_prov = json.loads(first["provenance"].read_text())
    assert first_prov["supersedes"] == "older_format_build"
    files = [p for p in first["folder"].rglob("*") if p.is_file()]
    before = {p: p.read_bytes() for p in files}
    second = build_viewer.build_viewer_bundle_set([bundle], out, now=now)
    assert second["folder"] != first["folder"]
    assert second["folder"].name.startswith("20261127-120000-2_")
    assert (out / "LATEST.txt").read_text().strip() == second["folder"].name
    prov = json.loads(second["provenance"].read_text())
    assert prov["supersedes"] == first["folder"].name
    assert {p: p.read_bytes() for p in files} == before
    with pytest.raises(FileExistsError):
        (first["folder"] / "index.html").open("x")


def test_main_add_keeps_runs_and_labels(
    runs_root: Path, tmp_path: Path, capsys
) -> None:
    out = tmp_path / "builds"
    base = ["--root", str(runs_root), "--out", str(out)]
    assert adapt.main([*base, "--job", "runA", "--label", "runA=First"]) == 0
    assert adapt.main([*base, "--add", "runB"]) == 0
    manifest = json.loads(
        (build_viewer.latest_build(out) / "manifest.json").read_text()
    )
    assert [(r["run_id"], r["label"]) for r in manifest["runs"]] == [
        ("runA", "First"),
        ("runB", "runB"),
    ]
    folders = sorted(p.name for p in out.iterdir() if p.is_dir())
    assert adapt.main([*base, "--add", "runB"]) == 0
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == folders
    text = (build_viewer.latest_build(out) / "provenance.json").read_text()
    assert str(tmp_path) not in text
    capsys.readouterr()


def test_main_add_live_snapshot_rebuilt_scored_run_kept(
    runs_root: Path, tmp_path: Path, capsys
) -> None:
    out = tmp_path / "builds"
    base = ["--root", str(runs_root), "--out", str(out)]
    _live_run(runs_root / "live1")
    assert adapt.main([*base, "--job", "runA", "--job", "live1"]) == 0
    first = build_viewer.latest_build(out)
    assert adapt.main([*base, "--add", "live1"]) == 0
    second = build_viewer.latest_build(out)
    assert second != first
    manifest = json.loads((second / "manifest.json").read_text())
    assert [r["run_id"] for r in manifest["runs"]] == ["runA", "live1"]
    assert adapt.main([*base, "--add", "runA"]) == 0
    assert build_viewer.latest_build(out) == second
    capsys.readouterr()


def test_viz_explorer_with_defaults_fills_only_missing(monkeypatch) -> None:
    import viz_explorer

    monkeypatch.setattr(viz_explorer.config, "RESULTS_DIR", Path("/r/vm"))
    monkeypatch.setattr(viz_explorer.config, "EARLIER_RESULTS", (Path("/r/sh"),))
    args = viz_explorer.with_defaults(["--add", "j1"])
    pairs = list(zip(args[2::2], args[3::2], strict=True))
    assert pairs[:3] == [
        ("--root", "/r/vm"),
        ("--root", "/r/sh"),
        ("--out", "/r/sh/viz/explorer"),
    ]
    assert pairs[3][0] == "--meanings" and Path(pairs[3][1]).is_file()
    kept = viz_explorer.with_defaults(["--add", "j1", "--out=/x", "--root", "/y"])
    assert kept[:5] == ["--add", "j1", "--out=/x", "--root", "/y"]
    assert kept[5:7] == ["--meanings", str(viz_explorer.MEANINGS)] and len(kept) == 7


def test_viz_explorer_input_meanings_pattern_filled_missing_raises() -> None:
    import viz_explorer

    meanings = {"a.toml": {"x.*.y": "Y of {1}"}, "_words": {"k1": "kilo"}}
    runs = [{"inputs": [{"title": "a.toml", "fields": [{"key": "x.k1.y"}]}]}]
    assert viz_explorer.input_meanings(runs, meanings) == {
        "a.toml": {"x.k1.y": "Y of kilo"}
    }
    runs[0]["inputs"][0]["fields"].append({"key": "z", "description": "own"})
    assert "z" not in viz_explorer.input_meanings(runs, meanings)["a.toml"]
    runs[0]["inputs"][0]["fields"].append({"key": "q"})
    with pytest.raises(ValueError, match="a.toml q"):
        viz_explorer.input_meanings(runs, meanings)


def test_chaos_unknown_kinds_and_values_strict_json(tmp_path: Path) -> None:
    events = [
        _ev(1.0, "new_arm", "never_seen", entity_id="X9", value=float("inf")),
        _ev(2.0, "agents", "claim", claim_id="c1", words=None, model={"kind": "odd"}),
        {"t_h": float("nan"), "arm": "agents", "kind": "step"},
        _ev(3.0, "agents", "verdict", request_id=None, verdict=None),
    ]
    _write_export(tmp_path / "c", "c", events, score=None)
    bundle = adapt.adapt_run(tmp_path / "c")
    text = schema.to_strict_json(bundle)
    assert "NaN" not in text and "Infinity" not in text
    assert "new_arm" in bundle["meta"]["arms"]
    assert bundle["meta"]["model_claims"]["unknown"] == 1


def _roots() -> list[Path]:
    return [Path(p) for p in os.environ.get(adapt.ROOTS_ENV, "").split(os.pathsep) if p]


def _real_runs() -> list[Path]:
    wanted = {r for r in os.environ.get("VIZ_TEST_RUNS", "").split(",") if r}
    found = []
    for root in (r for r in _roots() if r.is_dir()):
        for folder in sorted(root.iterdir()):
            scored = (folder / "score.json").is_file()
            if scored and (folder / "explorer_run.json").is_file():
                if not wanted or folder.name in wanted:
                    found.append(folder)
    return found


def _arm_problems(run_id: str, row: dict, s: dict) -> list[tuple]:
    """Differences between one scorecard row and the arm's score."""
    cells, wins, sv = row["cells"], s["windows"], s["saving"]
    want = {
        "caught": f"{sum(bool(d) for d in s['detected'])} / "
        f"{sum(w is not None for w in wins)}",
        "wafers": sum(
            n
            for n, w in zip(s["wafers"], wins, strict=True)
            if w and w.get("count_kind", "wafer") == "wafer"
        ),
        "wrong": s["wrong_inspections"],
        "false_leads": s["false_leads"],
    }
    if sv.get("reference"):
        want["saved"] = "reference"
    elif "saved" in sv:
        tags = [adapt.UNEARNED_WORDS[c][0] for c in sv.get("unearned") or {}]
        money = adapt.usd_range(sv["saved"]["low"], sv["saved"]["high"])
        want["saved"] = money + (f" · {', '.join(tags)}" if tags else "")
    got = {k: cells[k] for k in want}
    out = [(run_id, cells["arm"], got, want)] if got != want else []
    for i, w in enumerate(wins):
        if w is not None and not str(cells[f"f{i}"]).startswith(f"{s['wafers'][i]} "):
            out.append((run_id, cells["arm"], i, cells[f"f{i}"]))
    return out


@pytest.mark.real_results
@pytest.mark.skipif(not _real_runs(), reason=f"no scored runs under {adapt.ROOTS_ENV}")
def test_real_runs_each_arm_matches_score() -> None:
    roots, problems = _roots(), []
    for folder in _real_runs():
        bundle = adapt.adapt_run(folder, roots=roots)
        score = json.loads((folder / "score.json").read_text())["score"]
        export = json.loads((folder / "explorer_run.json").read_text())
        rows = _table(bundle, "scorecard")["rows"]
        for row in rows:
            arm = LABEL_ARM.get(row["cells"]["arm"], row["cells"]["arm"])
            problems += _arm_problems(folder.name, row, score[arm])
        if len(rows) != len(score):
            problems.append((folder.name, "arms", len(rows), len(score)))
        flags = {
            (g["title"], f["key"]): bool(f.get("changed"))
            for g in export.get("inputs") or []
            for f in g.get("fields") or []
        }
        got = {
            (g["title"], f["key"]): f["changed"]
            for g in bundle["inputs"]
            for f in g["fields"]
        }
        if flags and flags != got:
            problems.append((folder.name, "inputs"))
        claims = export.get("model_claims")
        if claims and bundle["meta"]["model_claims"] != claims:
            problems.append((folder.name, "model_claims"))
        text = schema.to_strict_json(bundle)
        if build_viewer.LOCAL_PATH_RE.search(text) or any(
            str(r) in text for r in roots
        ):
            problems.append((folder.name, "local path"))
    assert not problems, problems[:10]


NODE_HARNESS = Path(__file__).resolve().with_name("viz_page_harness.mjs")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not on PATH")
def test_page_script_loads_guarded_in_node(runs_root: Path, tmp_path: Path) -> None:
    bundles = [
        adapt.adapt_run(runs_root / r, roots=[runs_root]) for r in ("runA", "runB")
    ]
    written = build_viewer.build_viewer_bundle_set(bundles, tmp_path / "builds")
    by_id = {p.stem: json.loads(p.read_text()) for p in written["runs"].glob("*.json")}
    (tmp_path / "bundles.json").write_text(json.dumps(by_id))
    args = [str(NODE_HARNESS), str(written["index"])]
    proc = subprocess.run(
        [shutil.which("node"), *args, str(tmp_path / "bundles.json")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result and all(result.values()), result
