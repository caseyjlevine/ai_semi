"""Model claims' fits on the Colab GPU (feature ``gpu_fit``), against the real
token proxy and fit job run locally on the CPU (no Colab)."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import sys
import threading
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest
from test_agents import fab_rows, team

from ai_semi.agents import gpu
from ai_semi.agents.kept import read
from ai_semi.agents.sandbox import VIEWS, Sandbox
from ai_semi.agents.tools import Claim
from ai_semi.config import ROOT, load
from ai_semi.released import ReleasedTables
from ai_semi.types import Row

MODEL = (  # a learned model: only these go to the GPU
    "from sklearn.linear_model import LinearRegression\n"
    "def fit(tables):\n    n = float(len(tables['sensor']))\n"
    "    return LinearRegression().fit([[0.0], [1.0]], [n, n])\n"
    "def value(frame, state):\n    return frame.x_mean + state.intercept_"
)
MEDIANS = (  # block 4's kind of "model": peers' medians of one sensor
    "def fit(tables):\n"
    "    return tables['sensor'].groupby('chamber_id')['x_mean'].median().to_dict()\n"
    "def value(frame, state):\n    return frame.x_mean - frame.chamber_id.map(state)"
)
STATISTIC = (
    "This fit returned no fitted scikit-learn or torch model, so it ran as a "
    "statistic on the VM, not on the GPU."
)
ARGS = {"view": "sensor", "column": "fitted", "entity_type": "etch_chamber"}
ARGS |= {"entity_id": "C3", "direction": 1, "since_h": 6.0, "code": MODEL}
# colab_llm.sh up, stubbed: notes its settings, then leaves the token
START = """import json, os, pathlib, sys, time
seen = {k: os.environ.get(k) for k in ("COLAB_MODELS", "COLAB_CLI")}
with open(sys.argv[1], "a") as handle:
    handle.write(json.dumps(seen) + "\\n")
time.sleep(float(sys.argv[2]))
if sys.argv[3] == "fail":
    raise SystemExit("no runtime from any of: A100 H100 L4")
state = pathlib.Path(os.environ["XDG_RUNTIME_DIR"], "ai_semi_colab")
(state / "token").write_text("t0ken\\n")
"""


def stub_start(tmp_path, wait_s: float = 0.0, outcome: str = "up") -> list[str]:
    """The start command, stubbed: each start adds a line to ``starts.jsonl``."""
    log = str(tmp_path / "starts.jsonl")
    return [sys.executable, "-c", START, log, str(wait_s), outcome]


def starts(tmp_path) -> list[dict]:
    log = tmp_path / "starts.jsonl"
    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


@pytest.fixture(autouse=True)
def no_runtime_state(monkeypatch, tmp_path):
    """No live runtime's token file: tests never send the real token anywhere."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "no_runtime"))


@pytest.fixture
def colab(monkeypatch):
    """The Colab token proxy and its fit job, served on this machine's CPU."""
    monkeypatch.setenv("LLM_REMOTE_TOKEN", "t0ken")
    monkeypatch.setenv("FIT_JOB", str(ROOT / "scripts" / "colab_fit_job.py"))
    monkeypatch.setenv("FIT_HELPERS", str(ROOT / "src" / "ai_semi" / "methods"))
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
    url = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("LLM_REMOTE_URL", url)
    yield hits
    server.shutdown()


def gpu_team(tmp_path, **sandbox):
    method = team(tmp_path, features=["model_claims", "gpu_fit"])
    box = {"preload": ["sklearn.linear_model"], "gpu_fit_s": 60.0} | sandbox
    box.setdefault("gpu_wall_s", 120.0)
    box.setdefault("gpu_start", stub_start(tmp_path, outcome="fail"))  # never Colab
    method.acfg["sandbox"] = method.acfg["sandbox"] | box
    for rows in fab_rows([(6, 12)], 20)[:12]:
        method.tables.add(rows)
    method.now_h = 12.0
    return method


def fits(method) -> list[dict]:
    return [e["data"] for e in method.ctx.events.events if e["kind"] == "gpu_fit"]


def test_gpu_job_holds_only_the_jails_released_views(tmp_path):
    # Sealed data has no path out: the job is the code and the jail's own snapshot
    arm = tmp_path / "agents"
    (arm / "sealed").mkdir(parents=True)
    (arm / "sealed" / "plan.json").write_text('{"fault": "SEALED-MARKER"}')
    box = Sandbox(arm / "sandbox_work", load("agents")["sandbox"])
    tables = ReleasedTables()
    values = {"wafer_uid": "w1", "lot_id": "L1", "chamber_id": "C1", "x_mean": 2.0}
    tables.add([Row("sensor", 1.0, values)])
    box.snapshot(tables)
    box._write(pd.DataFrame({"x": ["SEALED-MARKER"]}), "_frame.pkl")  # not a view
    job = gpu.payload("def fit(tables): pass", box.folder, 30.0)
    assert set(job) == {"code", "tables", "wall_s"} and set(job["tables"]) == set(VIEWS)
    sensor = pd.read_parquet(io.BytesIO(base64.b64decode(job["tables"]["sensor"])))
    assert sensor.to_dict("list") == tables.view("sensor").to_dict("list")
    assert "SEALED-MARKER" not in json.dumps(job)


def test_gpu_fit_runs_once_remotely_scores_in_the_jail_and_charges_the_fit(
    tmp_path, colab
):
    method = gpu_team(tmp_path / "run")

    class Claimer:  # one role whose only act is the model claim
        role, tools = "test", []

        def run(self, team, live, library):
            team.role = "test"
            Claim().call(ARGS, team)
            return "", 0.0

    method.agents = [Claimer()]
    try:
        assert method._wake("sweep", []) == pytest.approx(60.0)  # the configured time
        (claim,) = method.new_claims
        (fit,) = fits(method)
        assert fit["ok"] and fit["gpu"] and claim.hyp.state
        # one fit; the version probe (before it) is POST /fit/probe
        assert [h for h in colab if h == "POST /fit"] == ["POST /fit"]
        frame = method.checker.frame(claim.hyp, method.tables, method.derive)
        assert np.allclose(frame["fitted"] - frame["x_mean"], 12 * 16)  # scored here
        assert colab.count("POST /fit") == 1  # never refitted
        assert not fit["started"] and starts(tmp_path / "run") == []  # it was up
    finally:
        method.close()


def claims_logged(method) -> list[dict]:
    return [e["data"] for e in method.ctx.events.events if e["kind"] == "claim"]


def test_gpu_fit_returning_a_fitted_sklearn_model_is_learned_and_named_by_class(
    tmp_path, colab
):
    # The fitted state decides what a model is, and only those go to the GPU
    method = gpu_team(tmp_path / "run")
    try:
        said = Claim().call(ARGS, method)
        assert "committed" in said and STATISTIC not in said
        assert colab.count("POST /fit") == 1
        (logged,) = claims_logged(method)
        named = {"kind": "learned", "class": "sklearn.linear_model.LinearRegression"}
        assert logged["model"] == named | {"gpu": True}
        records = read(method.ctx.store("kept"))
        (gpu_fit,) = [r for r in records if r["kind"] == "gpu_fit"]
        assert gpu_fit["outputs"]["model"] == named  # the kept record names it too
        (kept_claim,) = [r for r in records if r["kind"] == "claim"]
        assert kept_claim["model"] == named | {"gpu": True}
    finally:
        method.close()


@pytest.mark.slow  # 178 s alone on the VM (torch imported from the share, twice);
# over its 120 s fit limit under -n 2 (Nov 27): the freeze pass runs it by name
def test_gpu_fit_returning_a_torch_module_is_learned_and_fits_on_the_gpu(
    tmp_path, colab
):
    net = (
        "import torch\n"
        "def fit(tables):\n    torch.manual_seed(0)\n    return torch.nn.Linear(1, 1)\n"
        "def value(frame, state):\n    return frame.x_mean * 0 + state.bias.item()"
    )
    method = gpu_team(tmp_path / "run", preload=["torch"])
    try:
        assert "committed" in Claim().call(ARGS | {"code": net}, method)
        assert colab.count("POST /fit") == 1
        (logged,) = claims_logged(method)
        named = {"kind": "learned", "class": "torch Linear (1 layer)", "gpu": True}
        assert logged["model"] == named
    finally:
        method.close()


def test_gpu_fit_returning_peer_medians_is_a_statistic_that_never_leaves_the_vm(
    tmp_path, colab
):
    method = gpu_team(tmp_path / "run")
    try:
        said = Claim().call(ARGS | {"code": MEDIANS}, method)
        assert "committed" in said and said.endswith(STATISTIC)
        assert colab.count("POST /fit") == 0 and fits(method) == []  # never sent
        (claim,) = method.new_claims
        assert claim.hyp.state and getattr(method, "gpu_s", 0.0) == 0.0  # no GPU time
        (logged,) = claims_logged(method)
        assert logged["model"] == {"kind": "statistic", "class": None, "gpu": False}
        (fit,) = [r for r in read(method.ctx.store("kept")) if r["kind"] == "fit"]
        assert fit["outputs"]["model"] == {"kind": "statistic", "class": None}
    finally:
        method.close()


def test_gpu_fit_on_a_dead_runtime_fails_that_claim_and_the_rest_runs_on(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LLM_REMOTE_URL", "http://127.0.0.1:9")  # nothing listens
    method = gpu_team(tmp_path / "run")
    try:
        with pytest.raises(ValueError) as refused:  # not the agent's code
            Claim().call(ARGS, method)
        said = str(refused.value)
        assert said.startswith("GPU unavailable, so the code was not run: ")
        assert "no runtime from any of" in said and "code must run" not in said
        (fit,) = fits(method)
        assert not fit["ok"] and fit["error"] and method.new_claims == []
        assert fit["started"] and "no runtime from any of" in fit["error"]  # 043
        plain = ARGS | {"column": "x_mean", "code": ""}
        assert "committed" in Claim().call(plain, method)  # no fit: the run goes on
    finally:
        method.close()


def test_gpu_fit_whose_code_fails_on_the_vm_says_the_code_must_run_and_stays(
    tmp_path, colab
):
    # The fit runs in the VM's jail first; an error there (not a GPU need:
    # CUDA, memory, the time limit) fails the same way on the GPU, so it isn't sent
    method = gpu_team(tmp_path / "run")  # the runtime is up: its token is set
    broken = ARGS | {"code": MODEL.replace("n = float", "n = 1 / 0 or float")}
    try:
        with pytest.raises(ValueError, match="code must run on the sensor view"):
            Claim().call(broken, method)
        assert fits(method) == [] and "POST /fit" not in colab
        assert method.new_claims == []
    finally:
        method.close()


def test_gpu_proxy_refuses_a_fit_without_the_token(colab, monkeypatch):
    monkeypatch.setenv("LLM_REMOTE_TOKEN", "wrong")
    acfg = load("agents", {"team": {"features": ["gpu_fit"]}})
    acfg["sandbox"] |= {"gpu_fit_s": 60.0}
    assert "401" in gpu.provenance(acfg)["gpu"]
    monkeypatch.setenv("LLM_REMOTE_TOKEN", "t0ken")
    assert not gpu.provenance(acfg)["gpu"].startswith("unreachable")


def test_gpu_provenance_is_empty_when_off_and_needs_the_fit_charge_when_on():
    assert gpu.provenance(load("agents")) == {}
    acfg = load("agents", {"team": {"features": ["gpu_fit"]}})
    assert acfg["sandbox"].pop("gpu_fit_s") == 60.0  # the Nov 25 live check
    with pytest.raises(ValueError, match="gpu_fit_s"):  # a config without it
        gpu.provenance(acfg)


def test_gpu_feature_names_the_gpu_fit_in_both_tools():
    agents = load("agents", {"team": {"features": ["model_claims", "gpu_fit"]}})
    from ai_semi.agents.team import AgentTeam

    tools = AgentTeam(load("methods") | {"agents": agents}).agents
    described = {t.name: t.description for a in tools for t in a.tools}
    assert "GPU" in described["claim"] and "GPU" in described["run_python"]


def test_gpu_reads_the_token_from_the_runtime_state_at_each_call(
    colab, monkeypatch, tmp_path
):
    # A restarted runtime has a new token; a running job must not keep the old
    acfg = load("agents", {"team": {"features": ["gpu_fit"]}})
    acfg["sandbox"] |= {"gpu_fit_s": 60.0}
    monkeypatch.setenv("LLM_REMOTE_TOKEN", "stale")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    (tmp_path / "ai_semi_colab").mkdir()
    (tmp_path / "ai_semi_colab" / "token").write_text("t0ken\n")
    assert not gpu.provenance(acfg)["gpu"].startswith("unreachable")


def test_gpu_fit_whose_scoring_call_is_killed_fails_cleanly(
    tmp_path, colab, monkeypatch
):
    method = gpu_team(tmp_path / "run")
    try:
        method.run_code("print(1)")  # starts the jail
        killed = {"error": "no result: killed or over 60.0 s"}  # no stdout
        monkeypatch.setattr(method.sandbox, "run", lambda *args, **kwargs: killed)
        out = method.run_code(MODEL, method.tables.view("sensor"), fit=True)
        assert "killed" in out["error"]
    finally:
        method.close()


def test_gpu_fit_starts_a_down_runtime_once_and_later_fits_reuse_it(
    tmp_path, colab, monkeypatch
):
    # The GPU is not started until a fit needs it
    monkeypatch.delenv("LLM_REMOTE_TOKEN")  # no runtime yet: the proxy refuses
    monkeypatch.setitem(gpu.LOCAL, "colab_cli", tmp_path / "colab")
    method = gpu_team(tmp_path / "run", gpu_start=stub_start(tmp_path))
    try:
        for _ in range(2):
            out = method.run_code(MODEL, method.tables.view("sensor"), fit=True)
            assert not out.get("error") and out["state"]
        first, second = fits(method)
        assert first["ok"] and first["started"] and first["start_s"] > 0
        assert second["ok"] and not second["started"] and second["start_s"] == 0
        assert starts(tmp_path) == [
            {"COLAB_MODELS": "", "COLAB_CLI": str(tmp_path / "colab")}
        ]
        assert method.gpu_s == pytest.approx(2 * 60.0)  # the start isn't charged
    finally:
        method.close()


def test_gpu_fits_that_find_the_runtime_down_together_start_it_once(
    tmp_path, colab, monkeypatch
):
    monkeypatch.delenv("LLM_REMOTE_TOKEN")
    cfg = load("agents")["sandbox"] | {"gpu_start": stub_start(tmp_path, 1.0)}
    got = []
    threads = [threading.Thread(target=lambda: got.append(gpu.up(cfg))) for _ in "ab"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(u["started"] for u in got) == [False, True]  # the second waited
    assert len(starts(tmp_path)) == 1 and all(u["error"] == "" for u in got)


def test_gpu_provenance_of_a_down_runtime_says_on_demand_and_starts_nothing(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("LLM_REMOTE_URL", raising=False)  # never a live runtime
    acfg = load("agents", {"team": {"features": ["gpu_fit"]}})
    acfg["sandbox"] |= {
        "gpu_url": "http://127.0.0.1:9",
        "gpu_start": stub_start(tmp_path),
    }
    assert gpu.provenance(acfg)["gpu"].startswith("on demand")
    assert starts(tmp_path) == []
