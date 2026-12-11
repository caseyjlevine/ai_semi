"""The token proxy in front of Ollama on the Colab runtime.

``colab_llm.sh`` uploads this file to ``/content/proxy.py``; ``colab_llm_remote.sh``
starts it on 127.0.0.1:8000 with ``LLM_REMOTE_TOKEN`` set. It forwards only the four
Ollama paths the agents use, and only with the bearer token. Same behaviour as the
archived v5 proxy (``scripts/build_colab_notebook.py``, ``PROXY``).

For ``gpu_fit``, ``/fit``, with the same token, runs a model claim's fit on this
runtime (``FIT_JOB``, ``colab_fit_job.py`` uploaded as ``/content/fit_job.py``): POST a
job, get its state; GET names this runtime's GPU.
"""

import hmac
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN = os.environ["LLM_REMOTE_TOKEN"].encode()
UPSTREAM = "http://127.0.0.1:11434"
ALLOWED = ("/api/chat", "/api/tags", "/api/version", "/api/ps", "/fit")
FIT_JOB = os.environ.get("FIT_JOB", "/content/fit_job.py")


def gpu_name() -> str:
    """This runtime's GPU (``nvidia-smi``), or "none"."""
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        )  # fmt: skip
        return done.stdout.strip().splitlines()[0] if done.stdout.strip() else "none"
    except (OSError, subprocess.SubprocessError):
        return "none"


def fit(body: bytes | None) -> bytes:
    """Run one fit job in its own process (or, with no body, name the GPU)."""
    if not body:
        return json.dumps({"gpu": gpu_name()}).encode()
    wall_s = float(json.loads(body).get("wall_s", 900.0))
    try:
        env = {k: v for k, v in os.environ.items() if k != "LLM_REMOTE_TOKEN"}
        done = subprocess.run(  # agent code: not handed the token
            [sys.executable, FIT_JOB], input=body, capture_output=True, timeout=wall_s,
            env=env,
        )  # fmt: skip
        lines = done.stdout.decode(errors="replace").strip().splitlines()
        reply = (
            json.loads(lines[-1]) if lines else {"error": done.stderr[-1500:].decode()}
        )
    except subprocess.TimeoutExpired:
        reply = {"error": f"fit over {wall_s} s"}
    except ValueError:  # the job died before its reply line
        reply = {"error": done.stderr[-1500:].decode(errors="replace")}
    return json.dumps(reply | {"gpu": gpu_name()}).encode()


class Proxy(BaseHTTPRequestHandler):
    """Checks the token and the path, then forwards the request to Ollama."""

    def _forward(self) -> None:
        auth = self.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(auth, b"Bearer " + TOKEN):
            self.send_error(401, "bad token")
            return
        if not self.path.startswith(ALLOWED):
            self.send_error(404, "path not served")
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        kind = self.headers.get("Content-Type", "application/json")
        if self.path.startswith("/fit"):
            self._reply(200, fit(body), "application/json")
            return
        request = urllib.request.Request(
            UPSTREAM + self.path,
            data=body,
            method=self.command,
            headers={"Content-Type": kind},
        )
        try:
            with urllib.request.urlopen(request, timeout=900) as upstream:
                status, data = upstream.status, upstream.read()
                kind = upstream.headers.get("Content-Type", "application/json")
        except urllib.error.HTTPError as error:
            status, data, kind = error.code, error.read(), "application/json"
        self._reply(status, data, kind)

    def _reply(self, status: int, data: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _forward

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"{self.command} {self.path}\n")


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8000), Proxy).serve_forever()
