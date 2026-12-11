"""``colab_llm.sh up`` waits for its forward by the clock, and a start that still fails
takes its runtime down and names the step (a live start's
forward took about 10 minutes, and the failed start left the runtime running)."""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

from ai_semi.config import ROOT

# The Colab CLI, faked: one session whose state is a file
COLAB = """#!/usr/bin/env bash
echo "$*" >>"$FAKE/colab_calls"
case "$1" in
    status) [ "$(cat "$FAKE/session" 2>/dev/null)" = running ] && echo running ||
        echo "session not found" ;;
    new) echo running >"$FAKE/session" ;;
    stop) echo stopped >"$FAKE/session" ;;
esac
"""
# ssh, faked: setup commands read their input; the forward serves the port, or never
SSH = """#!/usr/bin/env bash
case " $* " in
    *" -N "*)
        [ "$FAKE_FORWARD" = never ] && exec sleep 600
        sleep 2
        exec python3 -m http.server "$PORT" --bind 127.0.0.1 ;;
    *llm_token*) echo t0ken ;;
    *) cat >/dev/null ;;
esac
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def up(
    tmp_path: Path, forward: str, wait_s: int, colab: str = COLAB
) -> subprocess.CompletedProcess:
    """``colab_llm.sh up`` against the fakes."""
    for name, text in (("colab", colab), ("ssh", SSH)):
        (tmp_path / name).write_text(text)
        (tmp_path / name).chmod(0o755)
    (tmp_path / "key").write_text("")
    (tmp_path / "xdg").mkdir(mode=0o700)
    env = os.environ | {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "FAKE": str(tmp_path),
        "FAKE_FORWARD": forward,
        "PORT": str(free_port()),
        "COLAB_CLI": str(tmp_path / "colab"),
        "COLAB_SSH_KEY": str(tmp_path / "key"),
        "XDG_RUNTIME_DIR": str(tmp_path / "xdg"),
        "COLAB_LOG_DIR": str(tmp_path / "logs"),
        "COLAB_MODELS": "",
        "COLAB_SKIP_CHECK": "1",
        "COLAB_GPU": "L4",
        "COLAB_FORWARD_WAIT_S": str(wait_s),
    }
    env["COLAB_LOCAL_PORT"] = env["PORT"]
    script = [str(ROOT / "scripts" / "colab_llm.sh")]
    run = {
        "env": env,
        "capture_output": True,
        "text": True,
        "stdin": subprocess.DEVNULL,
    }
    done = subprocess.run([*script, "up"], **run)
    done.down = lambda: subprocess.run([*script, "down"], **run)
    return done


def forward_pid(done: subprocess.CompletedProcess) -> int:
    """The forward supervisor's pid, as ``up`` logged it."""
    (line,) = [x for x in done.stdout.splitlines() if "forward supervisor pid" in x]
    return int(line.split("pid ")[1].split()[0])


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_forward_that_answers_inside_the_limit_starts(tmp_path):
    done = up(tmp_path, "answer", 60)
    try:
        assert done.returncode == 0, done.stderr[-500:]
        assert "stop" not in (tmp_path / "colab_calls").read_text()
        assert alive(forward_pid(done))
    finally:
        done.down()


def test_a_forward_that_never_answers_fails_names_the_step_and_takes_it_down(tmp_path):
    start = time.monotonic()
    done = up(tmp_path, "never", 5)
    assert done.returncode != 0 and time.monotonic() - start >= 4  # date +%s: 1 s steps
    assert (
        "up failed at forward" in (done.stdout + done.stderr).strip().splitlines()[-1]
    )
    assert (tmp_path / "session").read_text().strip() == "stopped"
    time.sleep(1)  # the supervisor's group was signalled; let it exit
    assert not alive(forward_pid(done))


def test_no_gpu_of_the_kind_fails_as_before_with_nothing_to_take_down(tmp_path):
    no_gpu = COLAB.replace('new) echo running >"$FAKE/session" ;;', "new) exit 1 ;;")
    done = up(tmp_path, "answer", 5, no_gpu)
    assert done.returncode != 0 and "no runtime from any of: L4" in done.stderr
    assert "stop" not in (tmp_path / "colab_calls").read_text()
