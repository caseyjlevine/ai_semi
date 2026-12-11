"""Job folders, provenance and feature sign-off; a short end-to-end job (smoke)."""

from __future__ import annotations

import json
import pickle

import pytest

from ai_semi import config, features, moves
from ai_semi.config import ROOT
from ai_semi.context import EventLog
from ai_semi.features import load_features
from ai_semi.job import Job, run_files, shard_files
from ai_semi.types import Action


def test_features_file_lists_known_statuses_and_existing_tests():
    for name, feature in load_features().items():
        assert feature["status"] in {"built", "signed_off"}, name
        assert all((ROOT / "tests" / test).exists() for test in feature["tests"]), name


def test_features_check_refuses_unsigned_unless_dev(monkeypatch):
    table = {
        "core": {"plugins": ["fab"], "status": "signed_off"},
        "new": {"plugins": ["commonality"], "status": "built"},
    }
    monkeypatch.setattr(features, "load_features", lambda: table)
    assert features.check(["fab"], dev=False) == {"core": "signed_off"}
    with pytest.raises(ValueError, match="not signed off"):
        features.check(["fab", "commonality"], dev=False)
    used = features.check(["fab", "commonality"], dev=True)
    assert used == {"core": "signed_off", "new": "built"}
    with pytest.raises(ValueError, match="no feature"):
        features.check(["mystery"], dev=True)


def test_job_id_is_content_addressed(tmp_path):
    a = Job({"run": {"job": {"seed": 1}}}, tmp_path)
    b = Job({"run": {"job": {"seed": 1}}}, tmp_path)
    c = Job({"run": {"job": {"seed": 2}}}, tmp_path)
    assert a.job_id == b.job_id != c.job_id


def test_job_unfinished_attempt_moves_to_attempts(tmp_path):
    job = Job({}, tmp_path)
    job.folder.mkdir(parents=True)
    (job.folder / "events.jsonl").write_text("old")
    job._fresh_folder()
    moved = list((job.folder / "attempts").glob("*/events.jsonl"))
    assert len(moved) == 1 and not (job.folder / "events.jsonl").exists()


@pytest.mark.smoke
def test_job_two_days_runs_scores_and_is_reused(tmp_path, tables):
    two_days = {"run": {"job": {"days": 2, "dev": True, "explorer": True}}}
    job = Job(two_days, tmp_path, tables)
    result = job.run()
    export = job.folder / "explorer_run.json"
    export.rename(tmp_path / "moved.json")  # as if the export had failed
    assert Job(two_days, tmp_path, tables).run() == result and export.exists()
    assert set(result["score"]) == {"status_quo", "spc"}
    assert result["score"]["status_quo"]["saving"]["reference"] is True
    provenance = json.loads((job.folder / "provenance.json").read_text())
    assert (
        provenance["code_version"] == job.code
        and provenance["config"]["run"]["job"]["days"] == 2
    )
    events = EventLog.read(job.folder / "events.jsonl")
    assert {e["arm"] for e in events} == {"status_quo", "spc"}
    assert (job.folder / "rows.jsonl.gz").exists() and (
        job.folder / "spc" / "sealed" / "truth.json"
    ).exists()
    assert Job(two_days, tmp_path, tables).run() == result


@pytest.mark.smoke
def test_job_continued_run_carries_fab_and_methods(tmp_path, tables, monkeypatch):
    shared = tmp_path / "shared"  # temp roots only, never local.toml's
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(config, "EARLIER_RESULTS", (shared,))
    first = Job({"run": {"job": {"days": 1, "dev": True}}}, tmp_path, tables)
    first.run()
    state = first.folder / "spc" / "state.pkl"
    saved = pickle.loads(state.read_bytes())  # as if day 1 had sent 40 requests
    saved["loop"] |= {"request_id": 40, "blocked_until": {"C9": 1e9}}
    start = next(e for e in EventLog.read(first.folder / "events.jsonl"))
    tool = next(x["id"] for x in start["data"]["entities"] if x["kind"] == "dep_tool")
    carried = [  # sent at the end of day 1, held and inspected on day 2
        Action(kind, "dep_tool", tool, at_h=at_h, until_h=26.0, request_id=40)
        for kind, at_h in (("hold", 24.0), ("inspect", 26.0))
    ]
    engineer = ({"": [26.0]}, carried)  # the fab's one engineer, busy until 26 h
    saved["loop"] |= {"engineer": engineer, "inspected": {tool: "dep_tool"}}
    state.write_bytes(pickle.dumps(saved))
    moves.finished(first.job_id, tmp_path, shared)  # it restores from the copy
    assert not first.folder.exists()
    with pytest.raises(ValueError, match="continue_from"):
        Job({"run": {"job": {"continue_from": "nope", "dev": True}}}, tmp_path).run()
    job = {"days": 1, "dev": True, "continue_from": first.job_id, "seed": 7}
    for changed in (
        {"methods": {"checker": {"kappa": 0.6}}},  # window_h is a 053 timing key
        {"fab": {"maintenance": {"repair_duration_h": 99.0}}},
    ):
        with pytest.raises(ValueError, match="settings"):  # they would be ignored
            Job({"run": {"job": job}} | changed, tmp_path).run()
    second = Job({"run": {"job": job}}, tmp_path, tables)
    result = second.run()
    sent = [
        e["data"]["request_id"]
        for e in EventLog.read(second.folder / "events.jsonl")
        if e["kind"] == "request" and e["arm"] == "spc"
    ]
    assert sent and min(sent) == 41  # GPU MVP run B restarted request ids at 1
    verdict = [
        e["data"]
        for e in EventLog.read(second.folder / "events.jsonl")
        if e["kind"] == "verdict" and e["data"]["request_id"] == 40
    ]  # scored without a KeyError, and priced as the dep tool it is
    assert len(verdict) == 1 and verdict[0]["entity_type"] == "dep_tool"
    assert verdict[0]["entity_id"] == tool and verdict[0]["verdict"] == "no_fault_found"
    provenance = json.loads((second.folder / "provenance.json").read_text())
    assert provenance["continued_from"] == first.job_id
    assert provenance["count_from_h"] == 24.0
    events = EventLog.read(second.folder / "events.jsonl")
    assert min(e["t_h"] for e in events) >= 24.0
    assert all(f["onset_h"] >= 24.0 for f in result["truth"]["faults"])
    saved = pickle.loads((second.folder / "spc" / "state.pkl").read_bytes())
    assert set(saved) == {"method", "ranker", "loop"} and saved["ranker"]["moves"]
    assert saved["loop"]["blocked_until"]["C9"] == 1e9


def test_code_version_covers_role_texts_and_wm2(tmp_path, monkeypatch):
    for path in ("src/ai_semi/a.py", "src/wm2/b.py", "configs/roles/r.md"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("x")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    versions = [config.code_version.__wrapped__()]
    for path in ("configs/roles/r.md", "src/wm2/b.py"):
        (tmp_path / path).write_text("y")
        versions.append(config.code_version.__wrapped__())
    assert len(set(versions)) == 3


def test_shard_files_takes_every_nth_sorted_file():
    files = [f"jobs/{name}.toml" for name in "edcba"]
    assert [p.stem for p in shard_files(files, "1/2")] == ["a", "c", "e"]
    assert [p.stem for p in shard_files(files, "2/2")] == ["b", "d"]
    assert len(shard_files(files, "1/1")) == 5
    for bad in ("0/2", "3/2", "2", "a/b"):
        with pytest.raises(ValueError, match="shard"):
            shard_files(files, bad)


@pytest.mark.smoke
def test_run_files_runs_jobs_in_worker_processes(tmp_path):
    for seed in (1, 2):
        text = f"[run.job]\nseed = {seed}\ndays = 1\ndev = true\n"
        (tmp_path / f"job{seed}.toml").write_text(text)
    files = sorted(tmp_path.glob("*.toml"))
    ids = run_files(files, workers=2, results=tmp_path / "results")
    assert len(set(ids.values())) == 2
    for job_id in ids.values():
        assert (tmp_path / "results" / "runs" / job_id / "score.json").exists()


def test_mvp_job_files_resolve_to_signed_off_jobs():
    import tomllib

    from ai_semi.config import CONFIG_DIR

    jobs = {}
    for name in ("mvp_a", "mvp_b", "check_ollama"):
        overrides = tomllib.loads((CONFIG_DIR / "jobs" / f"{name}.toml").read_text())
        jobs[name] = Job(overrides)
        assert features.check(jobs[name].plugins(), dev=False)  # all signed off
    a, b = (jobs[n].cfg["run"]["job"] for n in ("mvp_a", "mvp_b"))
    assert a["days"] == b["days"] == 21  # seeds and continue_from: set at launch
    assert len(a["arms"]) == 5 and a["ranker"] == "wm2" and a["explorer"]
    assert b["arms"] == a["arms"]
    assert jobs["mvp_a"].cfg["agents"]["team"]["llm"] == "ollama"


def test_human_mode_job_file_needs_sign_off_and_an_engineer_per_machine(tmp_path):
    import tomllib

    from ai_semi.config import CONFIG_DIR

    text = (CONFIG_DIR / "jobs" / "dev_human.toml").read_text()
    job = Job(tomllib.loads(text), tmp_path)
    assert job.cfg["run"]["job"]["arms"] == ["status_quo", "human", "agents"]
    for plugin in ("human", "machine_engineers", "watch_2sigma"):
        assert plugin in job.plugins(), plugin
    with pytest.raises(ValueError, match="not signed off"):
        features.check(job.plugins(), dev=False)
    alone = {"run": {"job": {"arms": ["human"], "dev": True}}}  # one fab engineer
    with pytest.raises(ValueError, match="engineers_per_machine"):
        Job(alone, tmp_path).run()


@pytest.mark.smoke
def test_human_mode_job_runs_and_scores_the_human_arm(tmp_path, tables):
    job = {"days": 4, "dev": True, "arms": ["status_quo", "human"], "explorer": True}
    run = {"job": job, "engineer": {"engineers_per_machine": 1}}
    done = Job({"run": run}, tmp_path, tables)
    result = done.run()
    assert set(result["score"]) == {"status_quo", "human"}
    assert "saving" in result["score"]["human"]
    from event_checks import problems, read_events
    from test_explorer import assert_contract

    export = assert_contract((done.folder / "explorer_run.json").read_text())
    assert export["meta"]["arms"] == ["status_quo", "human"]
    events = read_events(done.folder)
    human = [
        e["data"] for e in events if e["arm"] == "human" and e["kind"] == "request"
    ]
    streams = {r["stream"] for r in human if r["kind"] == "inspect"}
    assert streams and streams <= {"spc", "fixed_script", "commonality"}, human
    assert problems(events) == []


def test_job_carried_allows_cross_ranker_and_agent_upgrades_across_segments(
    tmp_path,
):
    from ai_semi.agents.team import AgentTeam
    from ai_semi.config import load
    from ai_semi.methods.human import Human
    from ai_semi.rankers import ThroughputRanker
    from ai_semi.released import ReleasedTables
    from ai_semi.types import Row
    from ai_semi.wm2_ranker import WM2Ranker

    old_overrides = {
        "run": {
            "job": {
                "arms": ["status_quo", "human", "agents"],
                "ranker": "wm1",
                "dev": True,
            },
            "engineer": {"engineers_per_machine": 1},
        },
        "agents": {
            "team": {"llm": "ollama", "features": ["carried_context"]},
            "roles": {"search": ["compare"], "test": ["claim"], "critic": ["review"]},
            "llm": {"options": {"num_ctx": 65536}},
        },
    }
    first = Job(old_overrides, tmp_path)
    first.folder.mkdir(parents=True)
    (first.folder / "provenance.json").write_text(json.dumps({"config": first.cfg}))
    sample_row = Row(
        "sensor",
        12.0,
        {"wafer_uid": "L1.1", "lot_id": "L1", "chamber_id": "C1", "x_mean": 1.0},
    )
    # A recorded WM1 run's saved ranker (WM1 was removed): throughput's
    # fields plus WM1's tables, settings, fit and weights, all plain values
    wm1, tables = ThroughputRanker(load("run")["ranker"]), ReleasedTables()
    tables.add([sample_row])
    wm1_state = wm1.state() | {"tables": tables, "wm": {"hidden": 32}, "fit": None}
    wm1_state |= {"next_fit_h": 24.0, "cache": {}, "weights": {"cell": [1, 2]}}
    wm1_state |= {"optimizer": {"step": 5}}
    human_m = Human(load("methods"))
    human_m.step(12.0, [sample_row])
    agent_m = AgentTeam(load("methods") | {"agents": first.cfg["agents"]})
    agent_m.tables.add([sample_row])
    states = {
        "status_quo": {"method": {}, "ranker": wm1_state, "loop": {}},
        "human": {
            "method": human_m.state(),
            "ranker": {"moves": wm1.moves},
            "loop": {},
        },
        "agents": {"method": agent_m.state(), "ranker": wm1_state, "loop": {}},
    }
    for arm, st in states.items():
        (first.folder / arm / "sealed").mkdir(parents=True)
        (first.folder / arm / "state.pkl").write_bytes(pickle.dumps(st))
        (first.folder / arm / "sealed" / "truth.json").write_text(
            json.dumps({"horizon_h": 1008.0})
        )
    # finished: scored (no score.json is a stopped run)
    (first.folder / "score.json").write_text("{}")

    cont_overrides = {
        "run": {
            "job": {
                "arms": ["status_quo", "human", "agents"],
                "ranker": "wm2",
                "dev": True,
                "continue_from": first.job_id,
            },
            "engineer": {"engineers_per_machine": 1},
        },
        "agents": {
            "team": {
                "llm": "ollama",
                "features": ["carried_context"],
                "window": 65536,
            },
            "llm": {"options": {"num_ctx": 131072}},
        },
    }
    second = Job(cont_overrides, tmp_path)
    expected = {"continued_from": first.job_id, "count_from_h": 1008.0}
    carried = second.carried()
    assert carried.pop("from_folder") == str(first.folder)  # found once
    assert carried == expected | {"settings_mapped": []}

    # WM2Ranker.load strips WM1 foreign keys and seeds from Human/AgentTeam tables
    ranker = WM2Ranker(second.cfg["run"]["ranker"] | {"fab": second.cfg["fab"]})
    ranker.load(states["agents"]["ranker"])
    assert not hasattr(ranker, "weights") and not hasattr(ranker, "wm")
    assert ranker.tables.now_h() == 12.0 and ranker._seeded

    ranker_h = WM2Ranker(second.cfg["run"]["ranker"] | {"fab": second.cfg["fab"]})
    loaded_h = Human(load("methods"))
    loaded_h.load(states["human"]["method"])
    ranker_h.load(states["human"]["ranker"])
    ranker_h.seed_tables(loaded_h.tables)
    assert ranker_h.tables.now_h() == 12.0 and ranker_h._seeded

    loaded_a = AgentTeam(load("methods") | {"agents": second.cfg["agents"]})
    loaded_a.load(states["agents"]["method"])
    assert "world_model:" in loaded_a.talks["search"].messages[0]["content"]


def test_ctx_gemini_a_job_id_provenance_explorer_and_input_meanings(tmp_path):
    import importlib.util
    import tomllib

    from ai_semi.config import CONFIG_DIR
    from ai_semi.explorer import ExplorerExport, inputs

    ctx_a = tomllib.loads((CONFIG_DIR / "jobs" / "ctx_a.toml").read_text())
    ctx_gem = tomllib.loads((CONFIG_DIR / "jobs" / "ctx_gemini_a.toml").read_text())
    assert ctx_a["agents"]["team"]["llm"] == "ollama"  # untouched!
    assert ctx_gem["agents"]["team"]["llm"] == "gemini"
    assert ctx_gem["agents"]["gemini"]["model"] == "gemini-4-neon-medium"
    assert ctx_gem["agents"]["gemini"]["max_usage_frac"] == pytest.approx(0.90)
    assert ctx_gem["agents"]["budgets"]["per_role_wake_budget"] is True
    assert ctx_gem["agents"]["budgets"]["role_tool_calls"] == {
        "search": 3,
        "test": 4,
        "critic": 3,
    }
    assert ctx_gem["agents"]["role_llm"]["search"]["model"] == "gemini-3.8-flash-medium"
    assert (
        ctx_gem["agents"]["role_llm"]["compact"]["model"] == "gemini-3.8-flash-medium"
    )
    assert ctx_gem["agents"]["role_llm"]["test"]["model"] == "gemini-4-neon-medium"
    assert ctx_gem["agents"]["role_llm"]["critic"]["model"] == "gemini-4-neon-medium"

    job_a, job_gem = Job(ctx_a, tmp_path), Job(ctx_gem, tmp_path)
    protected = {
        "03b408fafd36",
        "be1c88a8ba26",
        "cc3fbed4a299",
        "e0a3a3905217",
        "ef161ee00018",
        "06d016a675f1",
        "e6153fe1f623",
    }
    assert job_gem.job_id != job_a.job_id and job_gem.job_id not in protected
    assert "gemini" in job_gem.plugins()
    assert features.check(job_gem.plugins(), dev=True)["gemini_llm"] == "built"

    from ai_semi.agents.team import AgentTeam

    team_gem = AgentTeam(job_gem.cfg["methods"] | {"agents": job_gem.cfg["agents"]})
    assert team_gem.llms["search"].model == "gemini-3.8-flash-medium"
    assert team_gem.llms["compact"].model == "gemini-3.8-flash-medium"
    assert team_gem.llms["test"].model == "gemini-4-neon-medium"
    assert team_gem.llms["critic"].model == "gemini-4-neon-medium"
    assert len({id(llm.quota) for llm in team_gem.llms.values()}) == 1
    team_gem.close()

    # role_llm provider also registers in Job.plugins()
    mixed = Job(
        {
            "run": {"job": {"arms": ["status_quo", "agents"], "dev": True}},
            "agents": {"team": {"llm": "ollama"}, "role_llm": {"compact": "gemini"}},
        },
        tmp_path,
    )
    assert "ollama" in mixed.plugins() and "gemini" in mixed.plugins()

    prov = job_gem.provenance({"gemini_llm": "built"}, {})  # no job carried
    assert prov["llm_url"] == "agy://local"
    assert ExplorerExport.meta(prov)["model"] == "gemini-4-neon-medium"

    # Verify transcript.py job_facts + SKIP for quota_pause / quota_resume
    tspec = importlib.util.spec_from_file_location(
        "transcript_script", ROOT / "scripts" / "transcript.py"
    )
    tmod = importlib.util.module_from_spec(tspec)
    tspec.loader.exec_module(tmod)
    assert {"quota_pause", "quota_resume"} <= tmod.SKIP
    run_dir = tmp_path / job_gem.job_id
    run_dir.mkdir()
    (run_dir / "provenance.json").write_text(json.dumps(prov))
    assert "model gemini-4-neon-medium" in tmod.job_facts(run_dir)

    # Verify viz_input_meanings.json covers every key in ctx_gemini_a and role_llm
    vspec = importlib.util.spec_from_file_location(
        "viz_explorer_script", ROOT / "scripts" / "viz_explorer.py"
    )
    vmod = importlib.util.module_from_spec(vspec)
    vspec.loader.exec_module(vmod)
    meanings = json.loads((ROOT / "scripts" / "viz_input_meanings.json").read_text())
    role_over = Job(
        ctx_gem
        | {
            "agents": ctx_gem["agents"]
            | {
                "role_llm": {
                    "critic": "stub",
                    "compact": {"llm": "gemini", "model": "gemini-3.8-flash-high"},
                }
            }
        },
        tmp_path,
    )
    explained = vmod.input_meanings(
        [{"inputs": inputs(job_gem.cfg)}, {"inputs": inputs(role_over.cfg)}], meanings
    )
    assert "gemini.max_usage_frac" in explained["agents.toml"]
    assert "budgets.per_role_wake_budget" in explained["agents.toml"]
    assert "budgets.role_tool_calls.search" in explained["agents.toml"]
    assert "role_llm.search.model" in explained["agents.toml"]
    assert "llm.rates.gemini-4-neon-medium.prompt_tok_s" in explained["agents.toml"]
    assert "llm.rates.gemini-3.8-flash-high.prompt_tok_s" in explained["agents.toml"]
    assert "job.parallel_arms" in explained["run.toml"]


def test_parallel_arms_matches_sequential_score_events_and_rows(tmp_path, tables):
    import gzip

    from event_checks import problems, read_events
    from test_explorer import assert_contract

    base_job = {
        "seed": 4242,
        "days": 2,
        "arms": ["status_quo", "human", "agents"],
        "dev": True,
        "explorer": True,
    }
    eng = {"engineers_per_machine": 1}
    seq = Job(
        {"run": {"job": base_job | {"parallel_arms": False}, "engineer": eng}},
        tmp_path / "seq",
        tables,
    )
    par = Job(
        {"run": {"job": base_job | {"parallel_arms": True}, "engineer": eng}},
        tmp_path / "par",
        tables,
    )
    res_seq = seq.run()
    res_par = par.run()
    assert res_par == res_seq

    ev_seq = read_events(seq.folder)
    ev_par = read_events(par.folder)
    assert problems(ev_par) == []
    for arm in ("status_quo", "human", "agents"):
        mine_seq = [
            {k: v for k, v in e.items() if k != "wall_utc"}
            for e in ev_seq
            if e["arm"] == arm
        ]
        mine_par = [
            {k: v for k, v in e.items() if k != "wall_utc"}
            for e in ev_par
            if e["arm"] == arm
        ]
        assert mine_par == mine_seq

    with gzip.open(seq.folder / "rows.jsonl.gz", "rt") as hs:
        rows_seq = sorted(hs.read().splitlines())
    with gzip.open(par.folder / "rows.jsonl.gz", "rt") as hp:
        rows_par = sorted(hp.read().splitlines())
    assert len(rows_par) == len(rows_seq) > 0 and rows_par == rows_seq
    assert_contract((par.folder / "explorer_run.json").read_text())


def test_ctx_ollama_fair_a_matches_gemini_resources_and_input_meanings(tmp_path):
    import importlib.util
    import tomllib

    from ai_semi.agents.team import AgentTeam
    from ai_semi.config import CONFIG_DIR
    from ai_semi.explorer import inputs

    ctx_gem = tomllib.loads((CONFIG_DIR / "jobs" / "ctx_gemini_a.toml").read_text())
    ctx_fair = tomllib.loads(
        (CONFIG_DIR / "jobs" / "ctx_ollama_fair_a.toml").read_text()
    )
    job_gem, job_fair = Job(ctx_gem, tmp_path), Job(ctx_fair, tmp_path)

    # Identical fab/method/budget/window settings; only LLM provider & rates differ!
    assert job_fair.cfg["run"] == job_gem.cfg["run"]
    assert job_fair.cfg["fab"] == job_gem.cfg["fab"]
    assert job_fair.cfg["methods"] == job_gem.cfg["methods"]
    assert job_fair.cfg["agents"]["budgets"] == job_gem.cfg["agents"]["budgets"]
    assert (
        job_fair.cfg["agents"]["team"]["features"]
        == job_gem.cfg["agents"]["team"]["features"]
    )
    assert (
        job_fair.cfg["agents"]["team"]["window"]
        == job_gem.cfg["agents"]["team"]["window"]
        == 65536
    )
    assert job_fair.cfg["agents"]["team"]["llm"] == "ollama"
    assert job_fair.cfg["agents"]["llm"]["timeout_s"] == 1800
    opts = job_fair.cfg["agents"]["llm"]["options"]
    assert opts["num_ctx"] == 131072 and opts["num_predict"] == 20000
    rates = job_fair.cfg["agents"]["llm"]["rates"]["gpt-oss:20b"]
    assert rates["prompt_tok_s"] == pytest.approx(190573.27)
    assert rates["gen_tok_s"] == pytest.approx(139.58)

    # AgentTeam carried() validation passes with num_predict=20000 inside num_ctx=131072
    team_fair = AgentTeam(job_fair.cfg["methods"] | {"agents": job_fair.cfg["agents"]})
    assert len(team_fair.talks) == 3
    team_fair.close()

    protected = {
        "03b408fafd36",
        "06d016a675f1",
        "65b229574bc9",
        "6e5b957542c4",
        "be1c88a8ba26",
        "cc3fbed4a299",
        "e0a3a3905217",
        "ef161ee00018",
        "e6153fe1f623",
    }
    assert job_fair.job_id != job_gem.job_id
    assert job_fair.job_id not in protected

    vspec = importlib.util.spec_from_file_location(
        "viz_explorer_script", ROOT / "scripts" / "viz_explorer.py"
    )
    vmod = importlib.util.module_from_spec(vspec)
    vspec.loader.exec_module(vmod)
    meanings = json.loads((ROOT / "scripts" / "viz_input_meanings.json").read_text())
    explained = vmod.input_meanings([{"inputs": inputs(job_fair.cfg)}], meanings)
    assert "llm.rates.gpt-oss:20b.prompt_tok_s" in explained["agents.toml"]


def test_job_naming_the_removed_wm1_ranker_fails_with_a_clear_message(tmp_path):
    job = Job({"run": {"job": {"ranker": "wm1", "dev": True}}}, tmp_path)
    with pytest.raises(ValueError, match=r"ranker 'wm1'.*'throughput', 'wm2'"):
        job.run()  # one world model; WM1 is gone
    assert not job.folder.exists()


def test_continuation_maps_only_the_nov_22_setting_changes(tmp_path):
    """A run recorded before Nov 22 (its pools keys since renamed, and no
    checker.max_open_h) continues on today's code; what was mapped goes
    into provenance; any other difference still stops the run."""
    later = Job({"run": {"job": {"continue_from": "old", "dev": True}}}, tmp_path)
    old = json.loads(json.dumps(later.cfg))
    roles = old["fab"]["pools"].pop("roles")
    old["fab"]["pools"] |= {"etch": roles["etch"], "etch_after_clean": ""}
    later.cfg["fab"]["pools"]["roles"]["after_clean"] = ""  # off in both
    del old["methods"]["checker"]["max_open_h"]
    folder = tmp_path / "runs" / "old"
    for arm in later.cfg["run"]["job"]["arms"]:
        (folder / arm / "sealed").mkdir(parents=True)
        (folder / arm / "state.pkl").write_bytes(b"")
    truth = {"horizon_h": 48.0}
    (folder / "status_quo" / "sealed" / "truth.json").write_text(json.dumps(truth))
    (folder / "provenance.json").write_text(json.dumps({"config": old}))
    # finished: scored (no score.json is a stopped run)
    (folder / "score.json").write_text("{}")
    carried = later.carried()
    assert carried["count_from_h"] == 48.0 and len(carried["settings_mapped"]) == 2
    assert (
        later.provenance({}, carried)["settings_mapped"] == carried["settings_mapped"]
    )
    old["fab"]["timeline"]["wafers_per_lot"] = 24
    (folder / "provenance.json").write_text(json.dumps({"config": old}))
    with pytest.raises(ValueError, match=r"other \['fab'\] settings"):
        later.carried()


def test_job_continues_a_run_recorded_under_an_earlier_results_root(
    tmp_path, monkeypatch
):
    """New results go to the VM's disk and older runs stay where they were;
    a job continues one there (block 2 of a chain begun before the move)."""
    old, new = tmp_path / "old", tmp_path / "new"
    monkeypatch.setattr(config, "EARLIER_RESULTS", (old,))
    first = Job({"run": {"job": {"days": 1, "dev": True}}}, old)
    arms = first.cfg["run"]["job"]["arms"]
    for arm in arms:  # what a finished run leaves (a stand-in, in this test's folder)
        (first.folder / arm / "sealed").mkdir(parents=True)
        (first.folder / arm / "state.pkl").write_bytes(b"")
    (first.folder / arms[0] / "sealed" / "truth.json").write_text('{"horizon_h": 24.0}')
    record = json.dumps({"config": first.cfg}, default=str)
    (first.folder / "provenance.json").write_text(record)
    # finished: scored (no score.json is a stopped run)
    (first.folder / "score.json").write_text("{}")
    job = {"days": 1, "dev": True, "continue_from": first.job_id}
    carried = Job({"run": {"job": job}}, new).carried()
    assert (carried["continued_from"], carried["count_from_h"]) == (first.job_id, 24.0)
