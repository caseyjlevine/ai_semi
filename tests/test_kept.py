"""Every agent code run kept whole and rerun, and the Colab runtime's packages matched
to the VM's."""

from __future__ import annotations

import base64
import importlib.util
import json
import pickle
import shutil
import sys
import threading
import types
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest
from test_agents import fab_rows, team
from test_gpu import MODEL, colab, no_runtime_state, stub_start  # noqa: F401 (fixtures)

from ai_semi.agents import gpu, kept, rerun
from ai_semi.agents.sandbox import VIEWS
from ai_semi.agents.team import AgentTeam
from ai_semi.agents.tools import Claim
from ai_semi.config import ROOT, find, load
from ai_semi.context import EventLog, RunContext
from ai_semi.interfaces import LLM
from ai_semi.types import Reply

SEED = 424242  # the run's seed in these tests

OLD_MODEL = (  # an older test fit: a dict, from before fits were classified
    "def fit(tables):\n    return {'n': float(len(tables['sensor']))}\n"
    "def value(frame, state):\n    return frame.x_mean + state['n']"
)
LONG = (
    "import random, sys\n"
    "print('x' * 5000)\n"  # past the 4,000 characters an agent is shown
    "print('draw', random.random(), np.random.rand())\n"
    "print('to stderr', file=sys.stderr)\n"
    "open('/tmp/note.txt', 'w').write('kept')\n"
    "print(len(tables['sensor']))\n"
)
CLAIM = {"view": "sensor", "column": "fitted", "entity_type": "etch_chamber"}
CLAIM |= {"entity_id": "C3", "direction": 1, "since_h": 6.0, "code": MODEL}
# Block 3's run: on the shared folder (read at import: real roots)
BLOCK3 = find("runs/bb190d49020a/agents/state.pkl", missing_ok=True)


class Scripted(LLM):
    """Each role's canned tool calls on its first turn, then a plain reply."""

    name = "stub"

    def __init__(self, calls: dict[str, list[dict]]) -> None:
        self.model, self.rates, self.role = (
            "stub",
            load("agents")["llm"]["rates"]["stub"],
            "",
        )
        self.calls, self.turns = calls, {}

    def chat(self, messages, tools, options=None) -> Reply:
        n = self.turns[self.role] = self.turns.get(self.role, 0) + 1
        calls = self.calls.get(self.role, []) if n == 1 else []
        return Reply(f"{self.role} done", calls, 100, 20)


def script(method: AgentTeam, calls: dict[str, list[dict]]) -> None:
    llm = Scripted(calls)
    for agent in method.agents:
        agent.llm = llm


def make(tmp_path, features=("model_claims", "gpu_fit")) -> AgentTeam:
    """A team at hour 12 of a run folder like a job's, its jail without torch."""
    method = team(None, features=list(features))
    box = {"preload": [], "gpu_fit_s": 60.0, "gpu_wall_s": 600.0}  # a busy VM
    box["gpu_start"] = stub_start(tmp_path, outcome="fail")  # never Colab
    method.acfg["sandbox"] = method.acfg["sandbox"] | box
    for rows in fab_rows([(6, 12)], 20)[:12]:
        method.tables.add(rows)
    bind(method, tmp_path)
    method.now_h = method.ctx.now_h = 12.0
    return method


def bind(method: AgentTeam, folder: Path) -> None:
    """A run folder like a job's (``<job id>/agents``), with the run's seed."""
    (folder / "a1b2c3d4e5f6" / "agents").mkdir(parents=True, exist_ok=True)
    method.bind(
        RunContext("agents", folder / "a1b2c3d4e5f6" / "agents", EventLog(), SEED)
    )


def records(method: AgentTeam) -> list[dict]:
    return kept.read(method.ctx.folder / "kept")


def blob(method: AgentTeam, sha: str) -> bytes:
    return kept.unpack(kept.where(method.ctx.folder / "kept" / "blobs", sha))


def run_python(code: str) -> dict:
    return {"name": "run_python", "arguments": {"code": code}}


@pytest.fixture
def colab_home(tmp_path, monkeypatch):
    """The token proxy over a runtime home of its own (``/content`` on Colab): its fit
    job and helpers are copies, so an install there never touches the repo."""
    home = tmp_path / "colab_home"
    home.mkdir()
    shutil.copy(ROOT / "scripts" / "colab_fit_job.py", home / "fit_job.py")
    shutil.copy(
        ROOT / "src" / "ai_semi" / "methods" / "helpers.py", home / "helpers.py"
    )
    monkeypatch.setenv("FIT_HOME", str(home))
    monkeypatch.setenv("FIT_JOB", str(home / "fit_job.py"))  # read as the proxy loads
    monkeypatch.delenv("FIT_HELPERS", raising=False)
    monkeypatch.setenv("LLM_REMOTE_TOKEN", "t0ken")
    spec = importlib.util.spec_from_file_location(
        "colab_proxy", ROOT / "scripts" / "colab_proxy.py"
    )
    proxy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proxy)
    hits = []

    class Counted(proxy.Proxy):
        def log_message(self, fmt, *args):
            hits.append(f"{self.command} {self.path}")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Counted)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LLM_REMOTE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    yield types.SimpleNamespace(home=home, hits=hits)
    server.shutdown()


# A stand-in module per package, first on the path: it reports only its version
FAKE = """import json, pathlib
def fake(folder, versions):
    for name, version in versions.items():
        module = pathlib.Path(folder) / {"scikit-learn": "sklearn"}.get(name, name)
        module.mkdir(parents=True)
        (module / "__init__.py").write_text(f"__version__ = {version!r}\\n")
"""


def fake_site(folder: Path, versions: dict[str, str]) -> Path:
    """A site folder whose stand-in modules report these versions (the probe imports
    them; the tests' fits never do)."""
    scope = {}
    exec(FAKE, scope)
    scope["fake"](folder, versions)
    return folder


def fake_pip(monkeypatch, tmp_path, versions: dict[str, str] | None = None) -> None:
    """The runtime's pip, faked: the pins take (the real packages are the VM's), or
    ``versions`` stay in their place."""
    pip = tmp_path / "fake_pip.py"
    pip.write_text(
        FAKE + "import sys\nargs = sys.argv[1:]\n"
        "target = pathlib.Path(args[args.index('--target') + 1])\n"
        "target.mkdir(parents=True, exist_ok=True)\n"
        f"fake(target, json.loads({json.dumps(json.dumps(versions or {}))}))\n"
    )
    monkeypatch.setattr(gpu, "INSTALL", [sys.executable, str(pip)])


def test_a_scripted_run_keeps_every_code_call_whole_and_its_rerun_matches(
    tmp_path,
    colab,  # noqa: F811
):
    method = make(tmp_path)
    script(
        method,
        {"search": [run_python(LONG)], "test": [{"name": "claim", "arguments": CLAIM}]},
    )
    try:
        method._wake("sweep", [])
        (claim,) = method.new_claims
        for rows in fab_rows([(6, 40)], 40)[12:40]:  # later lots: checker windows
            method.tables.add(rows)
        method.now_h = 40.0
        method.checker.evaluate(method.tables, 40.0, 0.05, method.log, method.derive)
    finally:
        method.close()
    got = records(method)
    calls = [r for r in got if r["kind"] in kept.CALLS]
    by = {r["kind"]: [c for c in calls if c["kind"] == r["kind"]] for r in calls}
    assert set(by) == {"run_python", "fit", "gpu_fit", "value"}  # the VM trial first
    assert [c["call"] for c in calls] == [f"{n:06d}" for n in range(1, len(calls) + 1)]

    (py,) = by["run_python"]
    out = py["outputs"]
    assert len(out["stdout"]) > 5000 and "to stderr" in out["stderr"]
    assert blob(method, out["files"]["/tmp/note.txt"]) == b"kept"
    assert (
        py["role"] == "search" and py["tool"] == "run_python" and py["arm"] == "agents"
    )
    assert py["args"] == {"code": LONG} and py["code"] == LONG and py["t_h"] == 12.0
    assert set(py["inputs"]["tables"]) == {"sensor"} and out["wall_s"] > 0  # read
    assert set(py["inputs"]["views"]) == set(VIEWS)
    assert out["cpu_s"] >= 0 and out["error"] is None
    sensor = pickle.loads(blob(method, py["inputs"]["tables"]["sensor"]))
    assert str(len(sensor)) in out["stdout"].splitlines()[-1]
    assert py["seed"] not in (SEED, None) and str(SEED) not in json.dumps(py)
    assert set(py["versions"]) >= set(kept.CHECKED) | {"torch"}

    (fit,) = by["gpu_fit"]
    state = base64.b64encode(blob(method, fit["outputs"]["state"])).decode()
    assert state == claim.hyp.state and fit["outputs"]["gpu"]
    there = fit["outputs"]["versions"]["gpu"]  # the modules the fit itself imported
    assert {n: there[n] for n in ("numpy", "pandas")} == {
        n: fit["versions"][n] for n in ("numpy", "pandas")
    }
    assert there["scikit-learn"] == fit["versions"]["scikit-learn"]  # learned
    assert there["torch"] == "not imported"
    assert fit["outputs"]["wall_s"] > 0 and fit["tool"] == "claim"
    trial, *windows = by["value"]
    assert trial["inputs"]["fit_call"] == fit["call"] and trial["tool"] == "claim"
    frame = pickle.loads(blob(method, trial["inputs"]["frame"]))
    assert len(trial["outputs"]["values"]) == len(frame)
    assert windows and all(w["tool"] == "checker" for w in windows)
    assert all(w["claim_id"] == claim.claim_id for w in windows)
    checks = [r for r in got if r["kind"] == "check"]
    assert checks and {c["call"] for c in checks} <= {w["call"] for w in windows}
    assert all({"z", "e", "e_value", "window_start_h"} <= set(c) for c in checks)
    (made,) = [r for r in got if r["kind"] == "claim"]
    assert made["claim_id"] == claim.claim_id and fit["call"] in made["calls"]

    report = rerun.rerun(method.ctx.folder, tmp_path / "rerun", method.acfg)
    assert report["kept"] == report["rerun"] == len(calls) == len(report["matched"])
    assert report["mismatched"] == {} and report["fits_on"] == "cpu"


def test_rerun_reads_calls_kept_while_the_run_still_writes(tmp_path):
    method = make(tmp_path, ["model_claims"])
    try:
        method.run_code("print(1 + 1)")
        first = rerun.rerun(method.ctx.folder, tmp_path / "r1", method.acfg)
        method.run_code("print(np.random.rand())")
        with (method.ctx.folder / "kept" / kept.INDEX).open("a") as index:
            index.write('{"kind": "run_python", "call": "0000')  # a line mid-write
        second = rerun.rerun(
            method.ctx.folder, tmp_path / "r2", method.acfg, since="000001"
        )
    finally:
        method.close()
    assert first["kept"] == first["rerun"] == 1 and first["matched"] == ["000001"]
    assert second["kept"] == 2 and second["matched"] == ["000002"]


def test_tmp_files_it_cannot_keep_are_marked_and_the_jail_goes_on(tmp_path):
    # An unreadable file, or a sparse one of gigabytes
    method = make(tmp_path)
    code = (
        "import os\n"
        "open('/tmp/big', 'wb').truncate(3 * 2**30)\n"  # a memmap's file: sparse
        "open('/tmp/locked', 'w').write('x')\nos.chmod('/tmp/locked', 0)\n"
        "open('/tmp/small', 'w').write('kept')\nprint('ok')\n"
    )
    try:
        first, second = method.run_code(code), method.run_code("print('again')")
    finally:
        method.close()
    assert first["stdout"].strip() == "ok" and second["stdout"].strip() == "again"
    one, two = records(method)
    gone = one["outputs"]["files_not_kept"]
    assert "over the" in gone["/tmp/big"] and "PermissionError" in gone["/tmp/locked"]
    assert "/tmp/small" in one["outputs"]["files"]
    assert one["limits"]["kept_file_bytes"] == 64 * 2**20
    assert set(two["outputs"]["files_not_kept"]) == {"/tmp/big", "/tmp/locked"}


def test_a_resumed_job_reruns_its_carried_calls_from_the_stopped_job_archived_or_not(
    tmp_path,
):
    # Carried calls keep their blobs in the stopped
    # job, found through their "job" in runs/, then archive/ once it has moved there:
    # the archive/<id>* folder that holds the call's blobs (they are named by sha256)
    from ai_semi import config, saves

    method = make(tmp_path, ["model_claims"])
    try:
        method.run_code("open('/tmp/a.txt', 'w').write('from call 1')")
        method.run_code("print(open('/tmp/a.txt').read(), len(sensor))")
    finally:
        method.close()
    stopped = config.RESULTS_DIR / "runs" / "a1b2c3d4e5f6"
    shutil.copytree(method.ctx.folder.parent, stopped)
    arm = config.RESULTS_DIR / "runs" / "bbbbbbbbbbbb" / "agents"  # its resumer
    saves.carry(stopped / "agents", arm, saves.appended(stopped / "agents"))
    assert {r["job"] for r in kept.read(arm / "kept")} == {"a1b2c3d4e5f6"}
    assert not (arm / "kept" / "blobs").exists()  # the blobs stay where they are
    still = rerun.rerun(arm, tmp_path / "r1", method.acfg)
    archive = config.EARLIER_RESULTS[0] / "archive"  # the shared folder's
    crashed = archive / stopped.name / "agents" / "kept" / "blobs"  # an earlier try
    crashed.mkdir(parents=True)  # took the plain name; this one gets a stamp
    shutil.move(stopped, archive / f"{stopped.name}_20261127-120000")
    moved = rerun.rerun(arm, tmp_path / "r2", method.acfg)
    for report in (still, moved):
        assert report["kept"] == report["rerun"] == 2
        assert report["matched"] == ["000001", "000002"] and report["mismatched"] == {}
    with pytest.raises(FileNotFoundError):  # a continuation never reads the archive
        find("runs/a1b2c3d4e5f6")


def test_archived_blob_lookup_resolves_each_sha_across_partial_attempts(
    tmp_path, monkeypatch
):
    from ai_semi import config, saves

    vm_root, shared_root = tmp_path / "vm", tmp_path / "shared"
    monkeypatch.setattr(config, "RESULTS_DIR", vm_root)
    monkeypatch.setattr(config, "EARLIER_RESULTS", (shared_root,))
    method = make(tmp_path / "work", ["model_claims"])
    try:
        method.run_code("open('/tmp/a.txt', 'w').write('first')")
        method.run_code("print(open('/tmp/a.txt').read(), len(tables['sensor']))")
    finally:
        method.close()
    job_id = "c1a2b3d4e5f6"
    src_blobs = method.ctx.folder / "kept" / "blobs"
    all_shas = sorted(p.name for p in src_blobs.iterdir())
    assert len(all_shas) >= 2
    # Earlier crashed attempt in archive/<id> holds ONLY the first blob sha.
    first_try = shared_root / "archive" / job_id / "agents" / "kept" / "blobs"
    first_try.mkdir(parents=True)
    shutil.copy2(src_blobs / all_shas[0], first_try / all_shas[0])
    # Second attempt in archive/<id>_stamp holds the remaining blobs.
    second_try = (
        shared_root
        / "archive"
        / f"{job_id}_20261127-130000"
        / "agents"
        / "kept"
        / "blobs"
    )
    second_try.mkdir(parents=True)
    for sha in all_shas[1:]:
        shutil.copy2(src_blobs / sha, second_try / sha)
    # Carry kept/index.jsonl as if resumed from job_id.
    old_arm = tmp_path / "old_runs" / job_id / "agents"
    (old_arm / "kept").mkdir(parents=True)
    shutil.copy2(method.ctx.folder / "kept" / kept.INDEX, old_arm / "kept" / kept.INDEX)
    resumed_arm = vm_root / "runs" / "resumed12345" / "agents"
    saves.carry(old_arm, resumed_arm, saves.appended(old_arm))
    report = rerun.rerun(resumed_arm, tmp_path / "rerun_split", method.acfg)
    assert report["kept"] == report["rerun"] == 2
    assert report["matched"] == ["000001", "000002"] and report["mismatched"] == {}
    # Removing a needed blob raises loudly naming the missing sha and job.
    (second_try / all_shas[-1]).unlink()
    with pytest.raises(FileNotFoundError, match=job_id):
        rerun.rerun(resumed_arm, tmp_path / "rerun_miss", method.acfg)


def test_a_single_call_rerun_restores_the_jails_tmp_files_first(tmp_path):
    method = make(tmp_path, ["model_claims"])
    try:
        method.run_code("open('/tmp/a.txt', 'w').write('from call 1')")
        method.run_code("print(open('/tmp/a.txt').read())")
    finally:
        method.close()
    second = records(method)[1]
    assert set(second["inputs"]["tmp"]) == {"/tmp/a.txt"}
    report = rerun.rerun(method.ctx.folder, tmp_path / "r", method.acfg, call="000002")
    assert report["rerun"] == 1 and report["matched"] == ["000002"]


def test_each_call_is_seeded_one_way_from_the_run_seed_and_its_id(tmp_path):
    method = make(tmp_path, ["model_claims"])
    code = "print(np.random.get_state()[1][0], np.random.rand())"
    try:
        one, two = method.run_code(code)["stdout"], method.run_code(code)["stdout"]
    finally:
        method.close()
    first, second = records(method)
    assert one != two and first["seed"] != second["seed"]
    key = kept.key(SEED, method.ctx.folder)
    assert first["seed"] == kept.call_seed(key, "000001")
    assert (
        kept.call_seed(kept.key(SEED + 1, method.ctx.folder), "000001") != first["seed"]
    )
    assert "a1b2c3d4e5f6" in key  # the job id: no search over 6-digit seeds
    assert str(first["seed"]) in one and SEED not in (first["seed"], second["seed"])


def test_a_state_the_vm_cannot_load_tells_the_agent_so(tmp_path, monkeypatch):
    method = make(tmp_path)
    gone = types.ModuleType("gone_on_the_vm")  # a class the jail can't import
    monkeypatch.setitem(sys.modules, "gone_on_the_vm", gone)
    gone.Model = type("Model", (), {"__module__": "gone_on_the_vm"})
    state = base64.b64encode(pickle.dumps(gone.Model())).decode()
    monkeypatch.setattr(
        gpu, "up", lambda cfg, log=None: {"started": False, "start_s": 0.0, "error": ""}
    )
    monkeypatch.setattr(
        gpu, "_fit", lambda *a, **k: {"state": state, "gpu": "fake", "stdout": ""}
    )
    method.role = "test"
    try:
        with pytest.raises(
            ValueError, match="the fitted model could not be loaded on the VM: "
        ):
            Claim().call(CLAIM, method)
    finally:
        method.close()
    assert not method.new_claims


def test_a_runtime_with_other_versions_is_fixed_in_place_and_the_hour_logged(
    tmp_path, monkeypatch, colab_home
):
    old = fake_site(tmp_path / "old_site", {"scikit-learn": "1.6.1"})
    (colab_home.home / "vm_site.txt").write_text(str(old))
    fake_pip(monkeypatch, tmp_path)
    method = make(tmp_path)
    method.role = "test"
    try:
        Claim().call(CLAIM, method)
    finally:
        method.close()
    (fixed,) = [e for e in method.ctx.events.events if e["kind"] == "gpu_versions"]
    assert fixed["t_h"] == 12.0 and fixed["data"]["fixed"] is True
    assert fixed["data"]["before"]["scikit-learn"] == "1.6.1"
    assert fixed["data"]["gpu"] == {n: fixed["data"]["vm"][n] for n in kept.CHECKED}
    (fit,) = [r for r in records(method) if r["kind"] == "gpu_fit"]
    loaded = fit["outputs"]["versions"]["gpu"]  # the modules the fit itself imported
    assert loaded["numpy"] == kept.versions()["numpy"]
    assert loaded["scikit-learn"] == kept.versions()["scikit-learn"]  # fixed in place
    assert (colab_home.home / "vm_site.txt").read_text() != str(old)


def test_versions_that_still_differ_after_the_install_fail_the_start_clearly(
    tmp_path, monkeypatch, colab_home
):
    fake_pip(
        monkeypatch, tmp_path, {"scikit-learn": "1.6.1"}
    )  # the install doesn't take
    (colab_home.home / "vm_site.txt").write_text(
        str(fake_site(tmp_path / "s", {"scikit-learn": "1.6.1"}))
    )
    method = make(tmp_path)
    method.role = "test"
    vm = kept.versions()["scikit-learn"]
    want = "GPU unavailable, so the code was not run: .*"
    want += f"scikit-learn 1.6.1 on the GPU runtime, {vm} on the VM"
    try:
        with pytest.raises(ValueError, match=want):
            Claim().call(CLAIM, method)
    finally:
        method.close()
    assert "POST /fit" not in colab_home.hits  # no fit ran on that runtime


def test_an_old_clients_next_fit_succeeds_after_the_fix_in_place(
    tmp_path, monkeypatch, colab_home
):
    # The replay's client (older code) sends only code, tables and wall_s, and
    # its fit imports no package (a stand-in sklearn sits on the runtime before the fix)
    def old_fit() -> dict:
        frame = pd.DataFrame({"x_mean": [1.0, 2.0]})
        job = {
            "code": OLD_MODEL,
            "tables": {"sensor": base64.b64encode(frame.to_parquet()).decode()},
            "wall_s": 600.0,  # a busy VM: each job imports from the shared folder
        }
        request = urllib.request.Request(
            gpu.url(load("agents")["sandbox"], "/fit"),
            data=json.dumps(job).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer t0ken",
            },
        )
        with urllib.request.urlopen(request, timeout=660) as reply:
            return json.loads(reply.read())

    (colab_home.home / "vm_site.txt").write_text(
        str(fake_site(tmp_path / "s", {"scikit-learn": "1.6.1"}))
    )
    fake_pip(monkeypatch, tmp_path)
    before = old_fit()
    assert gpu.check(load("agents")["sandbox"])["fixed"] is True
    after = old_fit()
    for reply in (before, after):
        assert reply["state"] and not reply.get("error") and reply["gpu"]
    loaded = pickle.loads(base64.b64decode(after["state"]))
    assert loaded == {"n": 2.0}


@pytest.mark.skipif(not BLOCK3.exists(), reason="block 3's run is not on this machine")
def test_block_3s_saved_state_restores_under_this_code_and_keeps_a_wake(tmp_path):
    from ai_semi.job import restore

    cfg = load("methods")
    team_cfg = {
        "features": [
            "monitors",
            "tool_library",
            "case_memory",
            "think_time",
            "llm_cache",
            "watch_2sigma",
            "carried_context",
            "model_claims",
            "gpu_fit",
        ],
        "window": 65536,
    }
    agents = {"team": team_cfg, "llm": {"options": {"num_ctx": 65536}}}  # as Gemini's
    method = AgentTeam(cfg | {"agents": load("agents", agents)})
    restore(method, pickle.loads(BLOCK3.read_bytes())["method"], cfg["checker"])
    bind(method, tmp_path)
    script(method, {"search": [run_python("print(sorted(tables))")]})
    try:
        method._wake("sweep", [])
    finally:
        method.close()
    (py,) = records(method)
    assert py["outputs"]["error"] is None and "sensor" in py["outputs"]["stdout"]
    assert py["t_h"] == method.now_h and method.kept is not None
