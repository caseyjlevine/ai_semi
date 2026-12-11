"""Every agent code run, kept whole outside the jail so it can be rerun.

The record holds the data the agents gave their models, how they trained them and what
came out, so the same code can be run again.
Each run_python call, claim fit (in the jail or on the GPU) and value run (a claim's
trial and each checker pass) is one line of ``index.jsonl``, written whole in one
append after its blobs, so a reader never sees half a call. Tables, ``/tmp`` files and
fitted states are stored once each under ``blobs/``, by sha256, zlib-compressed (older
stores hold them raw), and a call keeps only the views its code read (block 5's whole
table snapshots took 9.2 GB). ``claim`` and ``check`` lines link the checker's verdicts
to the calls behind them.
"""

from __future__ import annotations

import base64
import dataclasses
import functools
import hashlib
import importlib.metadata
import json
import os
import re
import zlib
from pathlib import Path
from typing import Any

FIT = re.compile(r"^def fit\(", re.M)  # a model claim's code defines fit(tables)
INDEX = "index.jsonl"
CALLS = ("run_python", "fit", "gpu_fit", "value")  # the kinds of code run (not links)
CHECKED = ("numpy", "pandas", "scipy", "scikit-learn")  # a fitted state passes these
RECORDED = (*CHECKED, "torch")  # torch: recorded only (Colab's CUDA build differs)
Z = ".z"  # a compressed blob's suffix; one without it is raw (an older store)
LEVEL = 1  # zlib: 2.9x on block 5's tables at 0.5 s a snapshot


@functools.cache  # installs don't change under a running process
def versions(names: tuple[str, ...] = RECORDED) -> dict[str, str]:
    """This machine's installed versions of ``names`` ("missing" if not installed)."""
    out = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "missing"
    return out


def key(seed: int, folder: Path) -> str:
    """The per-call seeds' key: the run's seed, job id and arm. The job id hashes the
    whole config and code, so the jail can't search the 6-digit seeds back from it."""
    return f"{seed}:{Path(folder).parent.name}:{Path(folder).name}"


def call_seed(secret: str, call_id: str) -> int:
    """A call's seed for Python's random, numpy and torch: a keyed blake2b of its id
    (one-way, 32 bits)."""
    digest = hashlib.blake2b(call_id.encode(), key=secret.encode()[:64], digest_size=4)
    return int.from_bytes(digest.digest(), "big")


def read(folder: Path) -> list[dict[str, Any]]:
    """The index's complete lines (a last line still being written is left out)."""
    path = Path(folder) / INDEX
    if not path.exists():
        return []
    lines = path.read_bytes().split(b"\n")[:-1]  # after the last newline: unfinished
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:  # a torn line (a run killed mid-write): not a call
            continue
    return out


def where(blobs: Path, sha: str) -> Path:
    """A blob's file in ``blobs``: compressed, else raw (an older store's)."""
    packed = Path(blobs) / f"{sha}{Z}"
    return packed if packed.exists() else Path(blobs) / sha


def unpack(path: Path) -> bytes:
    """A blob's bytes, from either form."""
    data = Path(path).read_bytes()
    return zlib.decompress(data) if Path(path).name.endswith(Z) else data


class Kept:
    """The record of one arm's code runs.

    Args:
        folder: The arm's ``kept`` store (never mounted in the jail).
        secret: The per-call seeds' key (:func:`key`).
    """

    def __init__(self, folder: Path, secret: str) -> None:
        self.folder, self.secret = Path(folder), secret
        (self.folder / "blobs").mkdir(parents=True, exist_ok=True)
        self.n, self.vm = 0, versions()
        self.by_claim: dict[int, str] = {}  # claim id -> its last checker value run
        self.in_tool: dict[int, list[str]] = {}  # tool call -> the code runs it made
        self.fits: dict[str, dict] = {}  # a fit call -> its hour and tables
        for record in read(self.folder):  # a resumed arm goes on counting and linking
            if record.get("kind") in CALLS:
                self.n = max(self.n, int(record["call"]))
                self._book(record)
            if record.get("tool") == "checker" and record.get("claim_id") is not None:
                self.by_claim[record["claim_id"]] = record["call"]

    def next_call(self) -> tuple[str, int]:
        """A new call's id and seed."""
        self.n += 1
        call_id = f"{self.n:06d}"
        return call_id, call_seed(self.secret, call_id)

    def path(self, sha: str) -> Path:
        """Where a blob is kept (:func:`where`)."""
        return where(self.folder / "blobs", sha)

    def _store(self, sha: str, chunks) -> None:
        """A new blob, compressed, written whole or not at all."""
        blobs, packer = self.folder / "blobs", zlib.compressobj(LEVEL)
        tmp = blobs / f".{sha}.{os.getpid()}"
        with open(tmp, "wb") as out:
            for chunk in chunks:
                out.write(packer.compress(chunk))
            out.write(packer.flush())
        os.replace(tmp, blobs / f"{sha}{Z}")

    def put(self, data: bytes) -> str:
        """Keep bytes once; their sha256."""
        sha = hashlib.sha256(data).hexdigest()
        if not self.path(sha).exists():
            self._store(sha, [data])
        return sha

    def put_file(self, source: Path) -> str:
        """Keep a file once: its sha256."""
        digest = hashlib.sha256()
        with open(source, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        sha = digest.hexdigest()
        if not self.path(sha).exists():
            with open(source, "rb") as handle:
                self._store(sha, iter(lambda: handle.read(1 << 20), b""))
        return sha

    def write(self, record: dict[str, Any]) -> None:
        """Append one whole line (its blobs are already kept)."""
        self._book(record)
        line = (json.dumps(record, default=str) + "\n").encode()
        fd = os.open(self.folder / INDEX, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            while line:
                line = line[os.write(fd, line) :]
        finally:
            os.close(fd)

    def _book(self, record: dict[str, Any]) -> None:
        """A call's links: the tool call that made it, a fit's hour and tables."""
        if record.get("kind") in CALLS and record.get("tool_call") is not None:
            self.in_tool.setdefault(record["tool_call"], []).append(record["call"])
        if record.get("kind") in ("fit", "gpu_fit"):
            tables = sorted(record["inputs"]["tables"])
            fit_h = record["inputs"].get("fit_cutoff_h") or record.get("t_h")
            fit = {"fit_h": fit_h, "fit_call": record["call"]}
            self.fits[record["call"]] = fit | {"tables": tables}

    def note(self, kind: str, data: dict, tool_call: int | None, hyp: Any) -> None:
        """Link the checker's ``claim`` and ``check`` events to the runs behind them;
        a claim also keeps its hypothesis (its state by sha256)."""
        if kind == "claim":
            calls = self.in_tool.get(tool_call, []) if tool_call is not None else []
            claimed = dataclasses.asdict(hyp)
            raw = base64.b64decode(claimed["state"]) if claimed["state"] else b""
            claimed["state"] = self.put(raw) if raw else None
            head = {"kind": "claim", "tool_call": tool_call, "calls": calls}
            self.write(head | data | {"hypothesis": claimed})
        elif kind == "check":
            call = self.by_claim.get(data.get("claim_id"))
            self.write({"kind": "check", "call": call} | data)
