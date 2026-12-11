"""Explorer caps: data samples per machine and source, and the run-file size."""

from __future__ import annotations

import gzip
import json

import pytest

from ai_semi.config import ROOT
from ai_semi.explorer import (
    data_samples,
    fit_size,
    model_claims,
    model_words,
    row_entity,
)


def write_rows(path, rows: list[dict]) -> None:
    with gzip.open(path, "wt") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_row_entity_is_the_machine_that_made_or_measured_it():
    assert row_entity({"metrology_tool_id": "G1", "chamber_id": "C1"}) == "G1"
    assert row_entity({"tool_id": "T1", "chamber_id": "T1-A"}) == "T1-A"
    assert row_entity({"lot_id": "L1"}) == "line"


def test_data_samples_cap_spread_evenly_in_time_order(tmp_path):
    path = tmp_path / "rows.jsonl.gz"
    rows = [
        {
            "arm": "a",
            "source": "sensor",
            "known_at_h": float(t),
            "chamber_id": "C1",
            "x": t,
        }
        for t in range(1000, 0, -1)
    ]
    rows += [
        {"arm": "a", "source": "sensor", "known_at_h": 5.0, "chamber_id": "C2", "x": 0}
    ]
    rows += [
        {"arm": "b", "source": "sensor", "known_at_h": 1.0, "chamber_id": "C3", "x": 0}
    ]
    write_rows(path, rows)
    out = data_samples(path, "a", max_rows=100)
    sample = out["C1"]["sensor"]
    times = [r["t_h"] for r in sample]
    assert len(sample) == 100 and times == sorted(times)
    assert times[0] == 1.0 and times[-1] == 1000.0
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert max(gaps) - min(gaps) <= 1.0
    assert out["C2"]["sensor"] == [{"t_h": 5.0, "values": {"chamber_id": "C2", "x": 0}}]
    assert "C3" not in out


def test_fit_size_halves_samples_until_under_limit():
    calls = []

    def build(max_rows: int) -> dict:
        calls.append(max_rows)
        return {"data_samples": ["x" * 10] * max_rows}

    text = fit_size(build, max_rows=100, max_bytes=400)
    assert len(text.encode()) <= 400 and calls[:3] == [100, 50, 25]


def test_fit_size_raises_when_too_large_without_samples():
    with pytest.raises(ValueError):
        fit_size(lambda rows: {"events": ["y" * 1000]}, max_rows=4, max_bytes=100)


EVENT_KEYS = {"t_h", "arm", "source", "kind", "wall_utc", "data"}
META_KEYS = {"run_id", "label", "arms", "scenario", "seed", "model", "days"}
META_KEYS |= {"horizon_h", "step_h", "count_from_h", "continued_from", "code_version"}
META_KEYS |= {"samples_arm", "resumed_from", "resumed_at_h", "code_versions"}  # 050
ARM_SCORE = {"wafers", "detected", "ended_early", "end_h", "windows", "lost_t_h"}
ARM_SCORE |= {"wrong_inspections", "wrong_by_week", "false_leads", "false_by_week"}
ARM_SCORE |= {"saving"}
TRUTH = {"faults", "culprits", "lost", "mix_switch_h", "segments"}


def assert_contract(text: str, max_rows: int = 100) -> dict:
    """The explorer contract on one run file."""
    assert len(text.encode()) <= 15 * 1024 * 1024
    assert "/mnt/" not in text and "/home/" not in text
    doc = json.loads(text, parse_constant=lambda c: pytest.fail(f"JSON holds {c}"))
    assert doc["schema"] == "explorer_run/2"
    assert set(doc["meta"]) == META_KEYS and doc["meta"]["arms"]
    assert doc["meta"]["samples_arm"] in doc["meta"]["arms"]
    assert all({"id", "kind", "sister"} <= set(e) for e in doc["entities"])
    for group in doc["inputs"]:
        assert {"id", "title", "fields"} <= set(group)
        keys = {"key", "value", "unit", "default", "changed"}
        assert all(set(f) == keys for f in group["fields"])
    assert all(
        set(e) <= EVENT_KEYS and isinstance(e["t_h"], float) for e in doc["events"]
    )
    for machine in doc["data_samples"].values():
        for rows in machine.values():
            assert len(rows) <= max_rows and all(
                set(r) == {"t_h", "values"} for r in rows
            )
    if "score" in doc:
        assert set(doc["score"]) == set(doc["meta"]["arms"])
        n = len(doc["truth"]["faults"])
        for arm in doc["score"].values():
            assert ARM_SCORE <= set(arm) and len(arm["wafers"]) == n
        assert TRUTH <= set(doc["truth"]) and "money_note" in doc
        assert doc["truth"]["arm"] in doc["meta"]["arms"]
    return doc


def job_folder(tmp_path, nan: bool = True):
    """A finished two-arm job folder written by hand (the five inputs)."""
    from ai_semi.config import load

    config = {name: load(name) for name in ("run", "fab", "agents")}
    config["run"]["job"]["days"] = 1
    provenance = {"job_id": "abc", "config": config, "code_version": "v1"}
    provenance |= {"count_from_h": None, "continued_from": None}
    (tmp_path / "provenance.json").write_text(json.dumps(provenance))
    start = {"entities": [{"id": "C1", "kind": "etch_chamber", "sister": None}]}
    events = [{"t_h": 0.0, "arm": "status_quo", "source": "orchestrator"}]
    events[0] |= {"kind": "start", "wall_utc": "2026", "data": start}
    events.append(
        events[0] | {"kind": "new_kind", "data": {"z": float("nan") if nan else 1.0}}
    )
    events.append(events[0] | {"kind": "error", "data": {"error": f"{ROOT}/src/x.py"}})
    (tmp_path / "events.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events)
    )
    rows = [
        {
            "arm": "status_quo",
            "source": "sensor",
            "known_at_h": float(t),
            "chamber_id": "C1",
        }
        for t in range(300)
    ]
    write_rows(tmp_path / "rows.jsonl.gz", rows)
    return tmp_path


RIDGE = "sklearn.linear_model.Ridge"


def model_claim(model: dict | None, **data) -> dict:
    data = {"role": "test"} | data | ({"model": model} if model else {})
    return {"t_h": 1.0, "arm": "agents", "source": "agents", "kind": "claim"} | {
        "data": data
    }


def test_model_claims_count_learned_by_class_statistics_and_where_each_fitted():
    # The run summary and the explorer's model line, from claim events only
    learned = {"kind": "learned", "class": RIDGE, "gpu": True}
    statistic = {"kind": "statistic", "class": None, "gpu": False}
    events = [
        model_claim(learned),
        model_claim(learned),
        model_claim(learned | {"class": "torch MLP (3 layers)"}),
        model_claim(statistic),
        model_claim({"kind": "unknown", "class": None, "gpu": None}),  # before 050
        model_claim(learned | {"gpu": None}),  # a past model reused as is: no fit
        model_claim(statistic, carried=True),  # a continued run's re-log
        model_claim(learned, role="monitor:3"),  # a monitor's copy fits nothing
        model_claim(None),  # a plain column claim
    ]
    counts = model_claims(events)
    assert counts == {
        "claims": 6,
        "learned": {RIDGE: 3, "torch MLP (3 layers)": 1},
        "statistic": 1,
        "unknown": 1,
        "fitted_on_gpu": 3,
        "fitted_on_vm": 1,
    }
    assert model_words(counts) == (
        f"model claims: 4 learned ({RIDGE} 3, torch MLP (3 layers) 1), 1 statistic, "
        "1 from before task 050; fits: 3 on the GPU, 1 on the VM"
    )
    assert model_words(model_claims([])) == "model claims: none"


def test_explorer_export_writes_contract_file_without_score_for_a_real_fab(tmp_path):
    from ai_semi.explorer import ExplorerExport

    out = ExplorerExport(max_rows=20).write(job_folder(tmp_path))
    doc = assert_contract(out.read_text(), max_rows=20)
    assert "score" not in doc and "truth" not in doc
    assert [e["kind"] for e in doc["events"]] == ["start", "new_kind", "error"]
    assert (
        doc["events"][1]["data"]["z"] is None
    )  # NaN -> null, events otherwise verbatim
    assert doc["events"][2]["data"]["error"] == "src/x.py"  # no local paths
    assert doc["model_claims"] == model_claims([])  # counted by kind
    assert len(doc["data_samples"]["C1"]["sensor"]) == 20
    fields = {f["key"]: f for g in doc["inputs"] for f in g["fields"]}
    assert fields["job.days"]["changed"] and not fields["job.seed"]["changed"]
    assert fields["orchestrator.step_h"]["unit"] == "h"
    with pytest.raises(FileExistsError):  # a run file is never overwritten
        ExplorerExport().write(tmp_path)
    assert doc["meta"]["samples_arm"] == "status_quo"  # the first arm, no agents
    provenance = json.loads((tmp_path / "provenance.json").read_text())
    provenance["config"]["run"]["job"]["arms"] = ["status_quo", "agents", "spc"]
    assert ExplorerExport.meta(provenance)["samples_arm"] == "agents"
