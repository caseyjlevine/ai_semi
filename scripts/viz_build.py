"""Static HTML viewer builder speaking ``viz_bundle/1`` only.

Each build goes to a new folder ``<out>/<UTC stamp>_<code hash>/``: ``index.html`` (the
run list embedded), ``runs/<run_id>.json`` (fetched when a run is picked),
``manifest.json`` and ``provenance.json``. Nothing is overwritten: files are created
in exclusive mode, ``<out>/LATEST.txt`` names the newest build, and each build's
provenance names the one it supersedes. An optional single file
(``viewer_inline.html``) is written only when it fits the page size limit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from viz_schema import SCHEMA_VERSION, normalize_bundle, to_strict_json

TEMPLATE_PATH = Path(__file__).resolve().with_name("viz_template.html")
INLINE_PLACEHOLDER = "<!--__VIZ_INLINE_PAYLOAD__-->"
MAX_FILE_BYTES = 15 * 1024 * 1024  # one published file (artifact limit, with margin)
MAX_PAGE_BYTES = 16 * 1024 * 1024  # the rendered page
LATEST = "LATEST.txt"
MANIFEST_KEYS = (
    "run_id",
    "label",
    "title",
    "scored",
    "status",
    "t_start_h",
    "horizon_h",
    "arms",
    "default_arm",
    "continued_from",
    "code_version",
)
# Absolute local paths that must never reach a built file (besides the given roots).
LOCAL_PATH_RE = re.compile(r"/(?:mnt/hgfs|home/[^/\s\"'<>]+|Users/[^/\s\"'<>]+)/")
ENCODING_LEGEND: dict[str, dict[str, str]] = {
    "shapes": {
        "pill": "Registered claim",
        "chip": "Check, review or tool step",
        "chevron": "Lead, request or action",
        "diamond": "Verdict or fitted monitor",
        "triangle": "Runtime alert or trip",
        "tick": "Routine step",
    },
    "tones": {
        "fault": "True fault or harm only",
        "good": "Caught fault, accepted claim or promoted tool",
        "strong": "Strong evidence, claim or lead",
        "weak": "Open check or watch-level signal",
        "info": "Fit, monitor or measurement",
        "warn": "Runtime problem: error, quota pause or budget cap",
        "wrong": "Wrong inspection or false lead",
        "plain": "Investigation step",
        "muted": "Routine, closed or rejected",
    },
}


def _manifest_entry(bundle: dict[str, Any]) -> dict[str, Any]:
    meta = bundle["meta"]
    return {k: meta[k] for k in MANIFEST_KEYS} | {"file": f"runs/{meta['run_id']}.json"}


def compute_code_hash(template_path: Path = TEMPLATE_PATH) -> str:
    """A 12-character SHA-256 digest across schema, builder, template and adapter.

    Args:
        template_path: Path to the HTML viewer template.

    Returns:
        12-character lowercase hex digest.
    """
    here = Path(__file__).resolve()
    parts = [here.with_name("viz_schema.py"), here, template_path]
    adapters = sorted(here.parent.glob("viz_adapt*.py"))  # the adapters beside it
    blob = b"".join(p.read_bytes() for p in [*parts, *adapters] if p.is_file())
    return hashlib.sha256(blob).hexdigest()[:12]


def _embed_payload(html: str, payload_obj: dict[str, Any]) -> str:
    if INLINE_PLACEHOLDER not in html:
        raise ValueError(f"Template missing placeholder {INLINE_PLACEHOLDER!r}")
    escaped = to_strict_json(payload_obj).replace("</", "<\\/")
    tag = f'<script id="viz-inline-data" type="application/json">{escaped}</script>'
    return html.replace(INLINE_PLACEHOLDER, tag, 1)


def render_inline_html(
    bundles: Sequence[dict[str, Any]],
    build_meta: dict[str, Any],
    template_text: str | None = None,
) -> str:
    """Render a self-contained single-file HTML viewer with embedded JSON bundles.

    Args:
        bundles: Normalized ``viz_bundle/1`` dictionaries.
        build_meta: Provenance metadata dictionary for the build.
        template_text: Optional raw HTML template override.

    Returns:
        Complete HTML5 document string.
    """
    html = template_text if template_text is not None else TEMPLATE_PATH.read_text()
    manifest = {
        "schema": SCHEMA_VERSION,
        "mode": "inline",
        "build": build_meta,
        "runs": [_manifest_entry(b) for b in bundles],
        "bundles": {b["meta"]["run_id"]: b for b in bundles},
    }
    return _embed_payload(html, manifest)


def render_directory_html(
    manifest: dict[str, Any], template_text: str | None = None
) -> str:
    """Render ``index.html`` for directory mode with embedded lightweight manifest.

    Args:
        manifest: Manifest dictionary listing ``runs/<run_id>.json`` entries.
        template_text: Optional raw HTML template override.

    Returns:
        Complete HTML5 document string that fetches individual bundles on demand.
    """
    html = template_text if template_text is not None else TEMPLATE_PATH.read_text()
    return _embed_payload(html, manifest)


def latest_build(out_dir: Path) -> Path | None:
    """The newest build folder under ``out_dir`` (named by ``LATEST.txt``), if any."""
    latest = Path(out_dir) / LATEST
    if not latest.is_file():
        return None
    folder = latest.parent / latest.read_text().strip()
    return folder if (folder / "manifest.json").is_file() else None


def check_files(files: dict[str, str], guard_roots: Sequence[str] = ()) -> None:
    """Refuse a build with an oversized file or a local path in any file.

    Args:
        files: Published path -> text.
        guard_roots: Local folders (absolute) that must not appear in any file.

    Raises:
        ValueError: A file over :data:`MAX_FILE_BYTES` (the inline page over
            :data:`MAX_PAGE_BYTES`), or a file naming a local path.
    """
    big = {}
    for name, text in files.items():
        limit = MAX_PAGE_BYTES if name == "viewer_inline.html" else MAX_FILE_BYTES
        if (size := len(text.encode())) > limit:
            big[name] = size
    if big:
        raise ValueError(f"files over the size limit: {big}")
    home = str(Path.home())
    roots = [r.rstrip("/") for r in (*guard_roots, home) if r and r.rstrip("/")]
    leaks = sorted(
        name
        for name, text in files.items()
        if LOCAL_PATH_RE.search(text) or any(f"{r}/" in text for r in roots)
    )
    if leaks:
        raise ValueError(f"local paths in {leaks}")


def _new_folder(out_dir: Path, stamp: str, code_hash: str) -> Path:
    """Create ``<out>/<stamp>_<hash>`` (``<stamp>-<n>_<hash>`` in a same second)."""
    for suffix in ("", *(f"-{k}" for k in range(2, 100))):
        folder = out_dir / f"{stamp}{suffix}_{code_hash}"
        try:
            folder.mkdir(parents=True, exist_ok=False)
            return folder
        except FileExistsError:
            continue
    raise FileExistsError(f"no free build folder name under {out_dir}")


def build_viewer_bundle_set(
    raw_bundles: Sequence[dict[str, Any]],
    out_dir: Path,
    *,
    labels: dict[str, str] | None = None,
    write_inline: bool = False,
    input_sources: Sequence[str] = (),
    command: Sequence[str] = (),
    guard_roots: Sequence[str] = (),
    now: datetime | None = None,
) -> dict[str, Path]:
    """Normalize bundles and write a new build folder under ``out_dir``.

    Args:
        raw_bundles: Raw or normalized ``viz_bundle/1`` dicts, in picker order.
        out_dir: Parent folder of the stamped build folders.
        labels: Optional ``{run_id: label}`` overrides for the run picker.
        write_inline: Also write ``viewer_inline.html`` (refused over 16 MB).
        input_sources: Scrubbed source descriptions recorded in ``provenance.json``.
        command: Scrubbed command line recorded in ``provenance.json``.
        guard_roots: Local folders that must not appear in any written file.
        now: Build time (UTC); the current time when omitted.

    Returns:
        Output keys (``folder``, ``index``, ``manifest``, ``provenance``, ``runs``,
        and ``inline`` when written) -> paths.

    Raises:
        ValueError: No bundles, a duplicate ``run_id``, a label for no run, a file
            over its size limit, or a local path in a file.
    """
    if not raw_bundles:
        raise ValueError("At least one bundle is required to build the viewer.")
    label_map = labels or {}
    normalized: list[dict[str, Any]] = []
    for raw in raw_bundles:
        bundle = normalize_bundle(raw)
        rid = bundle["meta"]["run_id"]
        if any(b["meta"]["run_id"] == rid for b in normalized):
            raise ValueError(f"Duplicate run_id in viewer build: {rid!r}")
        if rid in label_map:
            bundle["meta"]["label"] = bundle["meta"]["title"] = label_map[rid]
        normalized.append(bundle)
    if unknown := sorted(set(label_map) - {b["meta"]["run_id"] for b in normalized}):
        raise ValueError(f"labels name runs not in the build: {unknown}")

    template_text = TEMPLATE_PATH.read_text(encoding="utf-8")
    code_hash = compute_code_hash(TEMPLATE_PATH)
    when = now or datetime.now(UTC)
    out_dir = Path(out_dir)
    latest = out_dir / LATEST  # names the build this one supersedes, of any format
    previous = latest.read_text().strip() if latest.is_file() else None
    build_meta = {
        "schema": SCHEMA_VERSION,
        "built_utc": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_hash": code_hash,
        "run_count": len(normalized),
        "run_ids": [b["meta"]["run_id"] for b in normalized],
    }
    manifest = {
        "schema": SCHEMA_VERSION,
        "mode": "directory",
        "build": build_meta,
        "runs": [_manifest_entry(b) for b in normalized],
    }
    files = {f"runs/{b['meta']['run_id']}.json": to_strict_json(b) for b in normalized}
    files |= {
        "manifest.json": to_strict_json(manifest, indent=2) + "\n",
        "index.html": render_directory_html(manifest, template_text),
        "provenance.json": json.dumps(
            build_meta
            | {
                "supersedes": previous or None,
                "command": list(command),
                "sources": list(input_sources),
                "encodings": ENCODING_LEGEND,
            },
            indent=2,
        )
        + "\n",
    }
    if write_inline:
        files["viewer_inline.html"] = render_inline_html(
            normalized, build_meta, template_text
        )
    check_files(files, guard_roots)

    folder = _new_folder(out_dir, when.strftime("%Y%m%d-%H%M%S"), code_hash)
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)
    tmp = out_dir / f".{LATEST}.{os.getpid()}"
    tmp.write_text(folder.name + "\n", encoding="utf-8")
    os.replace(tmp, out_dir / LATEST)
    written = {
        "folder": folder,
        "index": folder / "index.html",
        "manifest": folder / "manifest.json",
        "provenance": folder / "provenance.json",
        "runs": folder / "runs",
    }
    if write_inline:
        written["inline"] = folder / "viewer_inline.html"
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point building a viewer from ``viz_bundle/1`` JSON files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="parent of builds")
    parser.add_argument("--label", action="append", default=[], metavar="RUN_ID=TEXT")
    parser.add_argument("--inline", action="store_true")
    args = parser.parse_args(argv)
    labels = dict(item.split("=", 1) for item in args.label)
    bundles = [json.loads(p.read_text(encoding="utf-8")) for p in args.bundle]
    written = build_viewer_bundle_set(
        bundles,
        args.out,
        labels=labels,
        write_inline=args.inline,
        input_sources=[p.name for p in args.bundle],
        command=[Path(sys.argv[0]).name, *(argv or sys.argv[1:])],
    )
    print(written["folder"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
