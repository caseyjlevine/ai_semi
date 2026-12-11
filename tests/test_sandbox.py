"""The bubblewrap sandbox: one shared server (its start imports pandas once)."""

from __future__ import annotations

import base64
import dataclasses
import math
import pickle

import numpy as np
import pandas as pd
import pytest

from ai_semi.agents.agent import Agent
from ai_semi.agents.sandbox import Sandbox
from ai_semi.agents.tools import Claim, RunPython
from ai_semi.config import ROOT, load
from ai_semi.methods.checker import Hypothesis
from ai_semi.released import ReleasedTables
from ai_semi.types import Row


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    box = Sandbox(tmp_path_factory.mktemp("box") / "work", load("agents")["sandbox"])
    tables = ReleasedTables()
    rows = [
        {"wafer_uid": f"w{i}", "lot_id": f"L{i}", "chamber_id": "C1"} for i in range(5)
    ]
    tables.add(
        [Row("sensor", float(i), r | {"x_mean": float(i)}) for i, r in enumerate(rows)]
    )
    box.snapshot(tables)
    yield box
    box.close()


def test_sandbox_runs_code_on_snapshot_with_compare(sandbox):
    out = sandbox.run(
        "print(len(tables['sensor']), tables['sensor'].x_mean.sum(), compare.__name__)"
    )
    assert out.get("error") is None and out["stdout"].split() == [
        "5",
        "10.0",
        "compare",
    ]


def test_d_sandbox_cannot_read_outside_snapshot_or_use_network(sandbox, tmp_path):
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    (sealed / "truth.json").write_text("{}")
    for path in (sealed / "truth.json", ROOT / "README.md"):
        out = sandbox.run(f"open({str(path)!r}).read()")
        assert "FileNotFoundError" in out["error"], path
    out = sandbox.run(
        "import socket; socket.create_connection(('127.0.0.1', 11434), 1)"
    )
    assert out["error"] and "Error" in out["error"]
    assert "Read-only" in sandbox.run("open('/data/x.pkl', 'w')")["error"]


def test_sandbox_limits_kill_runaway_and_server_survives(sandbox):
    sandbox.cfg = sandbox.cfg | {"wall_s": 2.0}
    try:
        assert "no result" in sandbox.run("while True: pass")["error"]
        assert "MemoryError" in sandbox.run("b = bytearray(16 * 2**30)")["error"]
        assert sandbox.run("import os; os._exit(3)").get("error")
        assert (
            sandbox.run("b = bytearray(2**27); print('ok')")["stdout"].strip() == "ok"
        )
    finally:
        sandbox.cfg = load("agents")["sandbox"]


def test_sandbox_derives_values_and_team_uses_it(sandbox):
    frame = pd.DataFrame({"x_mean": [1.0, 2.0, float("nan")]})
    out = sandbox.run("def value(frame):\n    return frame.x_mean * 2", frame)
    assert out["values"] == [2.0, 4.0, None]
    from ai_semi.agents.team import AgentTeam
    from ai_semi.context import EventLog, RunContext

    team = AgentTeam(load("methods") | {"agents": load("agents")})
    team.bind(RunContext("agents", sandbox.folder.parent, EventLog()))
    team.sandbox = sandbox
    hyp = Hypothesis("sensor", "double", "etch_chamber", "chamber_id", "C1", 1, 0.0)
    hyp = dataclasses.replace(hyp, script="def value(f):\n    return f.x_mean * 2")
    assert team.derive(hyp, frame)["double"].tolist()[:2] == [2.0, 4.0]
    broken = dataclasses.replace(hyp, script="def value(f): raise KeyError('x')")
    assert all(math.isnan(v) for v in team.derive(broken, frame)["double"])
    assert team.ctx.events.events[-1]["kind"] == "error"
    call = {"name": "run_python", "arguments": {"code": "print(1); 1 / 0"}}
    out = Agent("search", [RunPython()], team.llm)._call(team, RunPython(), call)
    logged = team.ctx.events.events[-1]
    assert "ZeroDivisionError" in out and logged["data"]["result"] == "error"


def test_agent_code_cannot_write_to_the_server_reply_channel(sandbox):
    frame = pd.DataFrame({"x_mean": [1.0, 2.0]})
    stray = (
        "import os, sys\nos.write(1, b'stray\\n')\nprint('also', file=sys.__stdout__)"
    )
    first = sandbox.run(stray + "\ndef value(f):\n    return f.x_mean", frame)
    assert first.get("values") == [1.0, 2.0]  # its own reply, not the stray line
    assert sandbox.run("print('second')")["stdout"] == "second\n"


def test_sandbox_fits_a_model_only_when_asked_and_scores_with_the_state_given(sandbox):
    model = (
        "def fit(tables):\n    return {'n': 5 if 'sensor' in tables else -1}\n"
        "def value(frame, state):\n    return frame.x_mean * 0 + state['n']"
    )
    frame = pd.DataFrame({"x_mean": [1.0, 2.0]})
    fitted = sandbox.run(model, frame, fit=True)
    assert fitted.get("error") is None and fitted["values"] == [5.0, 5.0]
    given = base64.b64encode(pickle.dumps({"n": 7})).decode()
    assert sandbox.run(model, frame, state=given)["values"] == [7.0, 7.0]  # no refit
    assert "state" not in sandbox.run(model, frame, state=given)
    plain = sandbox.run("def value(f):\n    return f.x_mean", frame, fit=True)
    assert plain["values"] == [1.0, 2.0] and "state" not in plain
    net = (  # a class the code defines (a torch Module, say) pickles into the state
        "class Net:\n    def __init__(self, n):\n        self.n = n\n"
        "def fit(tables):\n    return Net(5)\n"
        "def value(frame, state):\n    return frame.x_mean * 0 + state.n"
    )
    fitted = sandbox.run(net, frame, fit=True)
    assert fitted.get("error") is None and fitted["state"]
    assert sandbox.run(net, frame, state=fitted["state"])["values"] == [5.0, 5.0]


@pytest.fixture(scope="module")
def models_box(tmp_path_factory):
    """A jail as the model_claims feature starts it: torch and sklearn preloaded."""
    cfg = load("agents")["sandbox"]
    box = Sandbox(tmp_path_factory.mktemp("models") / "work", cfg, cfg["preload"])
    box.snapshot(ReleasedTables())
    yield box
    box.close()


def test_jail_fits_sklearn_on_decoded_wafer_maps_within_its_limits(models_box):
    # run_python names only what works in the jail (its limits, one thread)
    from ai_semi.adapters.small import pack_map

    maps = [pack_map(np.eye(32)).hex(), pack_map(np.zeros((32, 32))).hex()]
    code = (
        "from sklearn.linear_model import LogisticRegression\n"
        f"x = np.stack([decode_wafer_map(m).ravel() for m in {maps!r}])\n"
        "model = LogisticRegression().fit(x, [1, 0])\n"
        "print(int(x.sum()), model.predict(x).tolist(), sep='|')"
    )
    out = models_box.run(code)
    assert out.get("error") is None, out.get("error")
    assert out["stdout"].strip() == "32|[1, 0]"


def test_jail_trains_a_torch_cnn_within_its_limits(models_box):
    # torch maps about 3 GB to import, so the cap is room past the server's
    code = (
        "import torch\n"
        "net = torch.nn.Sequential(torch.nn.Conv2d(1, 16, 3), torch.nn.ReLU(),\n"
        "    torch.nn.Flatten(), torch.nn.Linear(16 * 30 * 30, 2))\n"
        "x, y = torch.rand(256, 1, 32, 32), torch.randint(0, 2, (256,))\n"
        "opt = torch.optim.Adam(net.parameters())\n"
        "for _ in range(20):\n"
        "    opt.zero_grad(); torch.nn.functional.cross_entropy(net(x), y).backward()\n"
        "    opt.step()\n"
        "print(list(net(x).shape), torch.get_num_threads(), sep='|')"
    )
    out = models_box.run(code)
    assert out.get("error") is None, out.get("error")
    assert out["stdout"].strip() == "[256, 2]|1"


def test_jail_names_a_fitted_state_learned_by_class_else_a_statistic(models_box):
    # The fitted state decides what counts as a learned model, never the agent's words
    head = (
        "import numpy as np, torch\nfrom sklearn import ensemble, linear_model\n"
        "def value(frame, state):\n    return frame.x_mean\n"
        "def fit(tables):\n    x, y = np.arange(8.0).reshape(4, 2), np.arange(4.0)\n"
    )
    net = "torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.ReLU(), "
    net += "torch.nn.Linear(4, 1))"
    cases = {
        "{'C1': 1.5, 'C2': 2.0}": ("statistic", None),  # block 4's peer medians
        "np.median(x, axis=0)": ("statistic", None),
        "linear_model.Ridge()": ("statistic", None),  # never fitted
        "linear_model.Ridge().fit(x, y)": ("learned", "sklearn.linear_model.Ridge"),
        "{'model': ensemble.GradientBoostingRegressor().fit(x, y), 'cols': [0]}": (
            "learned",
            "sklearn.ensemble.GradientBoostingRegressor",
        ),
        net: ("learned", "torch Sequential (2 layers)"),
        f"{net}.state_dict()": ("learned", "torch state dict (4 tensors)"),
    }
    frame = pd.DataFrame({"x_mean": [1.0, 2.0]})
    for fitted, (kind, name) in cases.items():
        code = head + f"    return {fitted}\n"
        out = models_box.run(code, frame, fit=True)
        assert out.get("error") is None, out.get("error")
        assert out["model"] == {"kind": kind, "class": name}, fitted
        again = models_box.run(code, frame, state=out["state"])  # a stored state too
        assert again["model"] == out["model"] and "state" not in again


def test_model_claims_feature_names_the_libraries_and_fit_only_when_on():
    from ai_semi.agents.team import AgentTeam

    def described(features):
        agents = load("agents", {"team": {"features": features}})
        team = AgentTeam(load("methods") | {"agents": agents})
        return {t.name: t.description for a in team.agents for t in a.tools}

    off, on = described([]), described(["model_claims"])
    assert off["run_python"] == RunPython.description  # runs without it: unchanged
    assert off["claim"] == Claim.description
    for name in ("torch", "sklearn", "decode_wafer_map"):
        assert name in on["run_python"] and name not in off["run_python"]
    assert "fit(tables)" in on["claim"] and "value(frame, state)" in on["claim"]


def test_jail_loads_a_torch_saved_state_on_its_cpu(models_box):
    # A GPU fit's state comes back as torch.save output (CUDA tensors too)
    make = (
        "import base64, io, torch\nbuffer = io.BytesIO()\n"
        "torch.save({'w': torch.ones(2)}, buffer)\n"
        "print(base64.b64encode(buffer.getvalue()).decode())"
    )
    state = models_box.run(make)["stdout"].strip()
    code = "def value(frame, state):\n    return frame.x_mean * float(state['w'].sum())"
    out = models_box.run(code, pd.DataFrame({"x_mean": [1.0, 2.0]}), state=state)
    assert out.get("error") is None and out["values"] == [2.0, 4.0]
