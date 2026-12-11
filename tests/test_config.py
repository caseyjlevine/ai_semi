"""Where the code finds its inputs and results (the code runs from any clone)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from ai_semi import config

TEXT = {".py", ".toml", ".md", ".sh", ".ini", ".json", ".html", ".txt"}
SKIP = {".git", "results", "data", "__pycache__", ".venv", ".pytest_cache"}


def test_local_without_a_file_keeps_everything_inside_the_repo(tmp_path):
    paths = config.local(tmp_path)
    assert paths["data"] == tmp_path / "data"
    assert paths["course"] == tmp_path / "data" / "course"
    assert paths["earlier_results"] == [] and paths["archive"] is None
    assert paths["results"] == tmp_path / "results"  # new results stay in the repo


def test_local_reads_absolute_and_repo_relative_paths(tmp_path):
    text = 'data = "/srv/fab/data"\nearlier_results = ["old/results", "/srv/r"]\n'
    text += 'results = "/srv/out"\n'  # this machine's results root
    (tmp_path / "local.toml").write_text(text)
    paths = config.local(tmp_path)
    assert paths["data"] == Path("/srv/fab/data")
    assert paths["earlier_results"] == [tmp_path / "old" / "results", Path("/srv/r")]
    assert paths["course"] == tmp_path / "data" / "course"  # unset keys keep defaults
    assert paths["results"] == Path("/srv/out")


def test_local_refuses_an_unknown_key(tmp_path):
    (tmp_path / "local.toml").write_text('date = "/srv/data"\n')  # a typo of data
    with pytest.raises(ValueError, match="date"):
        config.local(tmp_path)


def test_find_looks_in_new_results_first_then_each_earlier_root(tmp_path, monkeypatch):
    new, old, older = tmp_path / "new", tmp_path / "old", tmp_path / "older"
    for root, jobs in ((new, "a"), (old, "ab"), (older, "bc")):
        for job in jobs:
            (root / "runs" / job).mkdir(parents=True)
    monkeypatch.setattr(config, "RESULTS_DIR", new)
    monkeypatch.setattr(config, "EARLIER_RESULTS", (old, older))
    assert config.find("runs/a") == new / "runs" / "a"
    assert config.find("runs/b") == old / "runs" / "b"
    assert config.find(Path("runs") / "c") == older / "runs" / "c"
    with pytest.raises(FileNotFoundError, match="runs/d"):
        config.find("runs/d")
    # a job's own results root first (tests and sweeps pass one), then the earlier
    assert config.find("runs/a", old) == old / "runs" / "a"
    assert config.find("runs/c", tmp_path / "elsewhere") == older / "runs" / "c"


@pytest.mark.real_results  # it checks the roots local.toml names
def test_repo_has_no_workspace_path_and_no_absolute_paths():
    assert not hasattr(config, "WORKSPACE")  # the repo isn't inside a known folder
    if "AI_SEMI_RESULTS" not in os.environ:  # new results go where local.toml says
        assert config.RESULTS_DIR == config.LOCAL["results"]
    banned = ["/mnt/" + "hgfs", "/home/" + "casey", "ai_semi_" + "proj"]
    found = []
    for path in config.ROOT.rglob("*"):
        parts = set(path.relative_to(config.ROOT).parts)
        if path.suffix in TEXT and not parts & SKIP and path.name != "local.toml":
            text = path.read_text(errors="replace")
            found += [f"{path.name}: {b}" for b in banned if b in text]
    assert not found


def test_nothing_a_commit_would_pick_up_is_over_1_mib_outside_lfs():
    """No large data file is checked in outside Git LFS, whose files sit in a single
    folder (lfs/, .gitattributes). Tracked files, and new ones that .gitignore lets in
    (read-only git)."""
    if shutil.which("git") is None or not (config.ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    listed = subprocess.run(
        ["git", "-C", str(config.ROOT), "ls-files", "-z", "--cached", "--others"]
        + ["--exclude-standard"],
        capture_output=True,
        check=True,
    ).stdout.decode()
    names = [name for name in listed.split("\0") if name]
    files = [config.ROOT / name for name in names if not name.startswith("lfs/")]
    large = [f.name for f in files if f.is_file() and f.stat().st_size > 2**20]
    assert files and not large


def test_llm_cache_writes_under_new_results_and_still_reads_earlier_entries(
    tmp_path, monkeypatch
):
    from ai_semi.agents.llm import read_cache, write_cache

    new, old = tmp_path / "new", tmp_path / "old"
    monkeypatch.setattr(config, "RESULTS_DIR", new)
    monkeypatch.setattr(config, "EARLIER_RESULTS", (old,))
    (old / "llm_cache").mkdir(parents=True)
    (old / "llm_cache" / "k1.json").write_text('{"a": 1}')
    assert read_cache("llm_cache", "k1") == {"a": 1}  # cached under the earlier root
    write_cache("llm_cache", "k2", {"b": 2})
    assert read_cache("llm_cache", "k2") == {"b": 2}
    assert not (old / "llm_cache" / "k2.json").exists()  # earlier roots: read only
    assert (new / "llm_cache" / "k2.json").exists() and read_cache(
        "llm_cache", "k3"
    ) is None
    write_cache(tmp_path / "own", "k4", {"c": 3})  # an absolute folder is kept as is
    assert read_cache(str(tmp_path / "own"), "k4") == {"c": 3}
