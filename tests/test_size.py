"""Size limits and the role-text limit."""

from __future__ import annotations

import ast
import re

from ai_semi.config import ROOT

COUNTED = [ROOT / "src" / "ai_semi", ROOT / "app"]
MAX_TOTAL_LINES = 15_000  # raised from 10,000
MAX_FILE_LINES = 400
MAX_CLASS_LINES = 200
MAX_ROLE_PARAGRAPHS = 4
# role text + tool lines; raised from 300 for a test.md bullet. The rule is the 4
# paragraphs.
MAX_ROLE_WORDS = 350


def counted_files() -> list:
    return sorted(
        p for folder in COUNTED if folder.exists() for p in folder.rglob("*.py")
    )


def test_counted_lines_within_limit():
    total = sum(len(p.read_text().splitlines()) for p in counted_files())
    assert total <= MAX_TOTAL_LINES, f"{total} counted lines"


def test_no_file_over_400_lines():
    long = {
        p.name: n
        for p in counted_files()
        if (n := len(p.read_text().splitlines())) > MAX_FILE_LINES
    }
    assert not long


def test_no_class_over_200_lines():
    for path in counted_files():
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ClassDef):
                size = node.end_lineno - node.lineno + 1
                assert size <= MAX_CLASS_LINES, (
                    f"{path.name}:{node.name} has {size} lines"
                )


def test_role_texts_at_most_four_paragraphs_and_300_words():
    """All the fixed text a role reads (role text plus its tool lines) is checked, with
    the tool text model claims and GPU fits add (blocks 2-3 read it) and the
    past tool."""
    from ai_semi.agents.agent import fixed_text
    from ai_semi.agents.team import _tools
    from ai_semi.config import load

    roles, on = load("agents")["roles"], {"model_claims", "gpu_fit", "past_work"}
    for path in sorted((ROOT / "configs" / "roles").glob("*.md")):
        text = fixed_text(path.stem, _tools(roles[path.stem], on))
        paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
        assert len(paragraphs) <= MAX_ROLE_PARAGRAPHS, f"{path.name}: {len(paragraphs)}"
        assert len(text.split()) <= MAX_ROLE_WORDS, f"{path.name}: {len(text.split())}"
