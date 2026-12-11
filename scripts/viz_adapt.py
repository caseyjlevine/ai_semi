"""Standalone stdlib-only adapter converting ``ai_semi`` runs to ``viz_bundle/1``.

Zero imports from ``ai_semi`` or ``wm2``. A run is found by its job id under the given
run roots. A finished run is read from its own ``explorer_run.json`` (events, score,
truth, its own settings record and data samples) plus ``provenance.json``; a run still
going is read from ``provenance.json``, ``events.jsonl`` and ``rows.jsonl.gz``. Only
top-level files of a run folder are opened: never a sealed folder.

Build a page (a new stamped folder each time, ``LATEST.txt`` names the newest):

    viz_explorer.py --root RUNS --root MORE_RUNS --meanings MEANINGS.json \
        --out BUILDS --job ID [--job ID ...] [--label ID=TEXT ...]
    viz_explorer.py --root RUNS --meanings MEANINGS.json --out BUILDS --add ID
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import sys
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from viz_build import build_viewer_bundle_set, latest_build
from viz_schema import SCHEMA_VERSION, humanize_key, normalize_bundle

SEALED_SEGMENTS: frozenset[str] = frozenset({"sealed", "sealed_faults", "sealed_plans"})
ROOTS_ENV = "VIZ_RUN_ROOTS"  # run roots, os.pathsep-separated, searched in order
MEANINGS_ENV = "VIZ_INPUT_MEANINGS"  # scripts/viz_input_meanings.json of the repo
FAULT_FOUND = "repaired"  # the one verdict with a fault; any other: a wrong inspection
MAX_SAMPLE_ROWS = 100  # per (machine, source), as the run export samples them
CODE_CUT = 3500  # characters of tool output kept per mark
ENTITY_KEYS = ("metrology_tool_id", "scanner_id", "chamber_id", "tool_id")

_SITE_PKG_RE = re.compile(r"/[^\s\"'<>]*?/site-packages")
_HGFS_RE = re.compile(r"/mnt/hgfs/[^/\s\"'<>]+")
_HOME_USER_RE = re.compile(r"/home/[^/\s\"'<>]+")
_CLAIM_WORDS_RE = re.compile(r"(.+) (up|down) on .+ since (-?[\d.]+) h")

ARM_LABELS = {"status_quo": "Waiting for sort", "human": "Human", "agents": "Agents"}
ARM_DASH = {"status_quo": "dotted", "human": "dashed", "agents": "solid"}
SOURCE_LABELS = {
    "lot_history": "Lot history",
    "dep": "Deposition",
    "sensor": "Sensor summaries",
    "litho": "Litho",
    "metrology": "Metrology",
    "defect": "Defect maps",
    "sort": "Wafer sort",
    "maintenance": "Maintenance log",
    "trace_stats": "Trace summaries",
}
UNEARNED_WORDS = {
    "luck": ("luck", "from a detection flagged as likely luck"),
    "ended_early": (
        "ended early",
        "from a fault it never found: an earlier lead's repair ended it",
    ),
    "not_detected": ("not detected", "from a fault it never found"),
    "only_in_status_quo": ("sort only", "from a fault only waiting for sort's run had"),
    "only_in_this_run": ("own fault", "from a fault only this arm's run had"),
}
TONE_LABELS = {
    "fault": "Fault (truth)",
    "good": "Found / accepted",
    "strong": "Strong claim / lead",
    "weak": "Open check",
    "info": "Fit / monitor",
    "warn": "Runtime problem",
    "wrong": "Wrong inspection",
    "plain": "Agent step",
    "muted": "Routine / closed",
}
UNIT_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("_usd_per_h", "USD/h"),
    ("_usd_per_sample", "USD/sample"),
    ("_nm_per_100_wafers", "nm/100 wafers"),
    ("_tok_s", "tok/s"),
    ("_wph", "wafers/h"),
    ("_usd", "USD"),
    ("_nm", "nm"),
    ("_um", "um"),
    ("_mv", "mV"),
    ("_mb", "MB"),
    ("_frac", "fraction"),
    ("_h", "h"),
    ("_s", "s"),
)
ENTITY_GROUPS: dict[str, tuple[str, str, int]] = {
    "etch_chamber": ("Etch chambers", "Etch chamber", 10),
    "dep_tool": ("Deposition tools", "Deposition tool", 20),
    "scanner": ("Litho scanners", "Litho scanner", 30),
    "metrology_tool": ("Metrology gauges", "Metrology gauge", 40),
}
LANES: list[dict[str, Any]] = [
    {"id": i, "label": lbl, "question": q, "order": o}
    for i, lbl, q, o in (
        ("outcomes", "Faults & verdicts", "What was found?", 10),
        ("decisions", "Leads & requests", "What was escalated?", 20),
        ("evidence", "Claims & checks", "What was tested?", 30),
        ("monitors", "Monitors & fits", "What was fitted?", 40),
        ("reasoning", "Agent work", "What did agents do?", 50),
        ("system", "Runtime", "Any runtime trouble?", 60),
    )
]
EVENT_BASE: dict[str, tuple[str, str, str, bool]] = {
    "start": ("system", "muted", "tick", True),
    "step": ("system", "muted", "tick", True),
    "llm_call": ("reasoning", "muted", "tick", True),
    "claim": ("evidence", "strong", "pill", False),
    "leads": ("decisions", "strong", "chevron", False),
    "lead_dropped": ("decisions", "muted", "chevron", False),
    "alarm": ("evidence", "weak", "tick", True),
    "monitor_built": ("monitors", "info", "diamond", False),
    "monitor_trip": ("evidence", "strong", "triangle", False),
    "gpu_versions": ("monitors", "info", "chip", False),
    "wm_fit": ("monitors", "info", "diamond", False),
    "library_promotion": ("monitors", "good", "pill", False),
    "threshold": ("monitors", "muted", "tick", True),
    "case_recall": ("reasoning", "plain", "chip", True),
    "case_write": ("reasoning", "plain", "pill", False),
    "quota_resume": ("system", "plain", "chip", False),
}
BANDS: dict[str, tuple[str, str, str, str]] = {
    # key: (tone, style, legend label, legend detail)
    "armed": (
        "fault",
        "outline",
        "Fault armed",
        "Planted fault armed, no wafer hit yet",
    ),
    "counting": (
        "fault",
        "solid",
        "Fault counting",
        "Wafers the scorer counts: from the first hit to the inspection that found it",
    ),
    "inspection": ("neutral", "hatched", "Inspection", "Machine down for inspection"),
    "hold": ("neutral", "band", "Hold", "Machine held: no new lots"),
    "wet_clean": ("neutral", "outline", "Wet clean", "Chamber wet clean"),
    "reroute": ("neutral", "dotted", "Rerouted", "Lots sent to another machine"),
    "repair": ("neutral", "dark", "Repair", "Machine repaired"),
}


def _rec(keys: str, *vals: Any) -> dict[str, Any]:
    return dict(zip(keys.split(","), vals, strict=True))


def _cols(spec: str) -> list[dict[str, str]]:
    return [_rec("key,label,align", *s.split(":")) for s in spec.split("|")]


def _tbl(
    tid: str, tab: str, arm: str, title: str, sub: str, cols: str, rows: list[dict]
) -> dict[str, Any]:
    return _rec(
        "id,tab,arm,title,subtitle,empty_message,columns,rows",
        tid,
        tab,
        arm,
        title,
        sub,
        "No rows recorded.",
        _cols(cols),
        rows,
    )


def _row(
    rid: str,
    tone: str,
    cells: dict[str, Any],
    summary: str,
    fields: dict[str, Any],
    jump_t: float | None = None,
    jump_trk: str | None = None,
    code: str | None = None,
    ms: dict[str, Any] | None = None,
    chart: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _rec(
        "id,tone,cells,summary,fields,code,mini_series,chart_ref,jump_t_h,jump_track_id",
        rid,
        tone,
        cells,
        summary,
        fields,
        code,
        ms,
        chart,
        jump_t,
        jump_trk,
    )


def _span(
    sid: str, arm: str, trk: str | None, band: str, sh: float, eh: float, summary: str
) -> dict[str, Any]:
    tone, style, label, _ = BANDS[band]
    return _rec(
        "id,arm,track_id,lane,start_h,end_h,label,tone,style,summary,fields",
        sid,
        arm,
        trk,
        "outcomes",
        sh,
        eh,
        label,
        tone,
        style,
        summary,
        {"kind": band, "start_h": round(sh, 2), "end_h": round(eh, 2)},
    )


def _ser(
    sid: str,
    arm: str,
    panel: str,
    title: str,
    unit: str,
    lbl: str,
    style: str,
    pts: list[list[float]],
    thrs: list[dict[str, Any]] | None = None,
    dash: str = "solid",
) -> dict[str, Any]:
    return _rec(
        "id,arm,panel,panel_title,unit,label,tone,style,dash,scale,points,thresholds",
        sid,
        arm,
        panel,
        title,
        unit,
        lbl,
        "plain",
        style,
        dash,
        "linear",
        pts,
        thrs or [],
    )


def _num(value: Any) -> float | None:
    """A finite float, else None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def assert_not_sealed(path: Path | str) -> Path:
    """Raise ``PermissionError`` if any path segment names a sealed truth folder.

    Args:
        path: Candidate filesystem path to validate before reading or listing.

    Returns:
        Validated ``Path`` object.

    Raises:
        PermissionError: If ``sealed``, ``sealed_faults``, or ``sealed_plans`` appears
            in either the raw or resolved path segments.
    """
    candidate = Path(path)
    for parts in (candidate.parts, candidate.resolve().parts):
        if any(seg in SEALED_SEGMENTS for seg in parts):
            raise PermissionError(f"Access to sealed truth is forbidden: {path}")
    return candidate


def walk_unsealed_files(folder: Path) -> Iterator[Path]:
    """Walk ``folder`` while pruning ``sealed`` and ``sealed_faults`` in place.

    Args:
        folder: Root directory to walk safely.

    Yields:
        Unsealed file paths inside ``folder``.
    """
    root = assert_not_sealed(folder)
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        dirnames[:] = [d for d in dirnames if d not in SEALED_SEGMENTS]
        base = assert_not_sealed(Path(dirpath))
        for fname in filenames:
            if fname not in SEALED_SEGMENTS:
                yield assert_not_sealed(base / fname)


def scrub_paths(value: Any, roots: Sequence[str | Path] = ()) -> Any:
    """Local folder, workspace, home and package paths made relative tokens.

    Args:
        value: Arbitrary string, list, or dictionary from run logs or tracebacks.
        roots: Local folders (the run roots, the meanings file's repo) to replace.

    Returns:
        The same structure with ``<site-packages>``, ``<root>``, ``<workspace>`` and
        ``<home>`` in place of local paths.
    """
    if isinstance(value, str):
        text = _SITE_PKG_RE.sub("<site-packages>", value)
        for prefix in sorted(
            (str(r).rstrip("/") for r in roots), key=len, reverse=True
        ):
            if prefix and prefix != "/":
                text = text.replace(prefix, "<root>")
        text = _HOME_USER_RE.sub("<home>", _HGFS_RE.sub("<workspace>", text))
        home_s = str(Path.home())
        return text.replace(home_s, "<home>") if home_s not in ("", "/") else text
    if isinstance(value, dict):
        return {k: scrub_paths(v, roots) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_paths(item, roots) for item in value]
    return value


def _flatten_config(table: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, val in table.items():
        full = f"{prefix}{key}"
        if isinstance(val, dict):
            flat.update(_flatten_config(val, f"{full}."))
        else:
            flat[full] = val
    return flat


def _lookup_meaning(meanings: dict[str, Any], group: str, key: str) -> str | None:
    table = meanings.get(group)
    if not isinstance(table, dict):
        return None
    if key in table:
        return str(table[key])
    parts = key.split(".")
    words = meanings.get("_words") if isinstance(meanings.get("_words"), dict) else {}
    for pattern, template in table.items():
        pat = pattern.split(".")
        if len(pat) != len(parts) or "*" not in pat:
            continue
        if all(p in ("*", s) for p, s in zip(pat, parts, strict=True)):
            text = str(template)
            stars = [s for p, s in zip(pat, parts, strict=True) if p == "*"]
            for idx, seg in enumerate(stars, 1):
                text = text.replace(f"{{{idx}}}", str(words.get(seg, seg)))
            return text
    return None


def _infer_unit(key: str) -> str | None:
    return next((u for suf, u in UNIT_SUFFIXES if key.endswith(suf)), None)


def _build_inputs(
    record: list[dict[str, Any]] | None,
    config: dict[str, Any],
    meanings: dict[str, Any],
) -> list[dict[str, Any]]:
    """The Inputs tab. "Changed" comes from the run's own record (its export compared
    each setting with its own code's defaults); a run with no record yet (still going)
    shows its values with no changed flags."""
    f_keys = "key,label,value,default,unit,changed,description"
    if isinstance(record, list) and record:
        groups = []
        for grp in (g for g in record if isinstance(g, dict)):
            title = str(grp.get("title") or f"{grp.get('id', 'config')}.toml")
            flds = [
                _rec(
                    f_keys,
                    str(f["key"]),
                    str(f["key"]),
                    f.get("value"),
                    f.get("default"),
                    f.get("unit") or _infer_unit(str(f["key"])),
                    bool(f.get("changed", False)),
                    str(f.get("description") or "").strip()
                    or _lookup_meaning(meanings, title, str(f["key"]))
                    or humanize_key(str(f["key"])),
                )
                for f in (grp.get("fields") or [])
                if isinstance(f, dict) and f.get("key")
            ]
            groups.append(
                _rec(
                    "id,title,note,fields", str(grp.get("id") or title), title, "", flds
                )
            )
        return groups
    note = "Running: changed flags come with the run's own record when it finishes."
    groups = []
    for name, table in (config or {}).items():
        if not isinstance(table, dict):
            continue
        title = f"{name.removesuffix('.toml')}.toml"
        flds = [
            _rec(
                f_keys,
                k,
                k,
                v,
                None,
                _infer_unit(k),
                False,
                _lookup_meaning(meanings, title, k) or humanize_key(k),
            )
            for k, v in _flatten_config(table).items()
        ]
        groups.append(_rec("id,title,note,fields", name, title, note, flds))
    return groups


def _setting(config: dict, record: list | None, group: str, key: str) -> Any:
    """One setting from the provenance config, else from the run's own record."""
    node: Any = config.get(group, {})
    for part in key.split("."):
        node = node.get(part) if isinstance(node, dict) else None
    if node is not None:
        return node
    for grp in record or []:
        if isinstance(grp, dict) and grp.get("title") == f"{group}.toml":
            for f in grp.get("fields") or []:
                if isinstance(f, dict) and f.get("key") == key:
                    return f.get("value")
    return None


def _format_entity_track(eid: str, kind: str | None, order: int) -> dict[str, Any]:
    rkind = (kind or "").strip()
    if not rkind:
        parts = eid.rsplit("_", 1)
        has_d = len(parts) == 2 and any(c.isdigit() for c in parts[1])
        rkind = "etch_chamber" if "-chamber-" in eid else (parts[0] if has_d else "")
    t_keys = "id,label,group_id,group_label,order"
    if rkind in ENTITY_GROUPS:
        glbl, pfx, gord = ENTITY_GROUPS[rkind]
        lbl = f"{pfx} {eid.replace('-chamber-', '-')}"
        return _rec(t_keys, eid, lbl, rkind, glbl, gord * 100 + order)
    if rkind:
        gn = humanize_key(rkind)
        lbl = f"{gn} {eid.removeprefix(f'{rkind}_')}"
        return _rec(t_keys, eid, lbl, rkind, f"{gn}s", 5000 + order)
    return _rec(t_keys, eid, f"Entity {eid}", "other", "Other entities", 8000 + order)


def _safe_parse_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if not isinstance(raw_args, str) or not raw_args.strip():
        return {}
    try:
        p = json.loads(raw_args)
        return p if isinstance(p, dict) else {"value": p}
    except json.JSONDecodeError:
        return {"raw_preview": raw_args}


def usd(val: float | None) -> str:
    """Whole dollars with a true minus sign, e.g. ``−$1,055,508``."""
    if val is None or not math.isfinite(val):
        return "–"
    return f"{'−' if val < 0 else ''}${abs(val):,.0f}"


def usd_range(low: float, high: float) -> str:
    """A saving's range in millions, lowest first (``−$1.06M to $0.40M``)."""
    lo, hi = sorted((low, high))

    def m(v: float) -> str:
        return f"{'−' if v < 0 else ''}${abs(v) / 1e6:.2f}M"

    if m(lo) == m(hi):
        return m(lo)
    return f"{m(lo)}{' to ' if lo < 0 else '–'}{m(hi)}"


def claim_reach(
    windows: list[dict[str, Any]],
    t_claim: float,
    null_n: int,
    cfg: dict[str, Any],
    *,
    new: bool | None = None,
    default_bar: float | None = None,
) -> tuple[float, float, float]:
    """The most evidence a claim can reach before it expires, its bar and its expiry.

    Port of ``scripts/viz_ledger.py`` ``reach``: each window gives at most
    kappa·(1+null)^(1-kappa), capped at √bar; windows not checked yet count at the
    latest. When checks log their null, the expiry clock starts once the
    null can support a pass, and ``max_open_h`` after registration ends it anyway.

    Args:
        windows: The claim's checks, oldest first: ``a`` (window start, h), ``thr``
            (its bar), and ``null_n`` when logged.
        t_claim: Registration hour (h).
        null_n: The null's size at registration.
        cfg: ``methods.toml [checker]`` of the run: ``kappa``, ``window_h``,
            ``expire_h``, ``max_open_h``, ``start_alpha``.
        new: The run logs each check's null (the ledger decides this per run);
            None decides from this claim's checks.
        default_bar: Bar of a claim with no check yet (the ledger takes the last
            bar of the run's claims); None takes 1/start_alpha.

    Returns:
        (reach, bar, expiry hour in h).
    """
    kappa, window_h, expire_h = cfg["kappa"], cfg["window_h"], cfg["expire_h"]
    bars = [w["thr"] for w in windows if w.get("thr")]
    bar = bars[-1] if bars else (default_bar or 1.0 / cfg["start_alpha"])
    if new is None:
        new = any("null_n" in w for w in windows)

    def most(n: int, b: float) -> float:
        return min(kappa * (1 + n) ** (1 - kappa), math.sqrt(b))

    seen = [
        {"a": w["a"], "thr": w.get("thr") or bar}
        | {"most": most(w.get("null_n", null_n), (w.get("thr") or bar) if new else bar)}
        for w in windows
    ] or [{"a": t_claim, "thr": bar, "most": most(null_n, bar)}]
    expires = t_claim + expire_h
    if new:
        can = (
            w
            for w in seen
            if w["most"] ** (expire_h / window_h) >= w["thr"] * 0.999999999
        )
        clock, latest = next((w["a"] for w in can), None), t_claim + cfg["max_open_h"]
        expires = latest if clock is None else min(clock + expire_h, latest)
    n_windows = max(1, math.ceil((expires - t_claim) / window_h - 1e-6))
    each = [w["most"] for w in seen][:n_windows]
    return math.prod(each) * each[-1] ** (n_windows - len(each)), bar, expires


def _cumulative_points(
    times_h: Sequence[float], t0: float, t1: float
) -> list[list[float]]:
    clean = sorted(
        float(t) for t in times_h if isinstance(t, int | float) and math.isfinite(t)
    )
    pts: list[list[float]] = [[round(t0, 3), 0.0]]
    if not clean:
        return [*pts, [round(t1, 3), 0.0]]
    bw, cnt, nxt = max((t1 - t0) / 240.0, 0.5), 0, clean[0]
    for tv in clean:
        if tv >= nxt and cnt > 0:
            pts.append([round(tv, 3), float(cnt)])
        cnt += 1
        if tv >= nxt:
            pts.append([round(tv, 3), float(cnt)])
            nxt = tv + bw
    if pts[-1][1] != float(cnt):
        pts.append([round(clean[-1], 3), float(cnt)])
    return [*pts, [round(t1, 3), float(cnt)]] if pts[-1][0] < t1 else pts


def model_kind(data: dict[str, Any]) -> tuple[str, str | None, bool | None] | None:
    """A claim's model: (``learned``/``statistic``/``unknown``, class, fit on GPU),
    None for a claim with no model. ``model: true`` is an older claim, whose kind
    was not recorded."""
    model = data.get("model")
    if model is True:
        return "unknown", None, None
    if not isinstance(model, dict):
        return None
    kind = model.get("kind")
    kind = kind if kind in ("learned", "statistic") else "unknown"
    gpu = model.get("gpu")
    return kind, model.get("class") if kind == "learned" else None, gpu


def model_claim_counts(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Model claims by kind, as the run export counts them (``explorer.model_claims``):
    a continued run's re-logs and the monitors' copies, which fit nothing, are left
    out."""
    out = {"claims": 0, "learned": {}, "statistic": 0, "unknown": 0}
    out |= {"fitted_on_gpu": 0, "fitted_on_vm": 0}
    for e in events:
        data = e.get("data") or {}
        if e.get("kind") != "claim" or not isinstance(data, dict):
            continue
        copy = data.get("carried") or str(data.get("role", "")).startswith("monitor:")
        found = model_kind(data)
        if copy or found is None:
            continue
        kind, cls, gpu = found
        out["claims"] += 1
        if kind == "learned":
            out["learned"][str(cls)] = out["learned"].get(str(cls), 0) + 1
        else:
            out[kind] += 1
        if gpu is not None:
            out["fitted_on_gpu" if gpu else "fitted_on_vm"] += 1
    return out


def model_words(counts: dict[str, Any]) -> str:
    """Model claim counts in a few words, e.g. ``2 learned, 1 statistic``."""
    if not counts.get("claims"):
        return "none"
    parts = []
    if n := sum(counts["learned"].values()):
        parts.append(f"{n} learned")
    if counts["statistic"]:
        parts.append(f"{counts['statistic']} statistic")
    if counts["unknown"]:
        parts.append(f"{counts['unknown']} kind unknown")
    return ", ".join(parts)


def find_run(job_id: str, roots: Sequence[Path]) -> Path:
    """The folder of job ``job_id``: the first root holding ``runs/<id>`` or ``<id>``.

    Raises:
        FileNotFoundError: In none of the roots.
    """
    for root in roots:
        for folder in (Path(root) / "runs" / job_id, Path(root) / job_id):
            if (assert_not_sealed(folder) / "provenance.json").is_file() or (
                folder / "explorer_run.json"
            ).is_file():
                return folder
    raise FileNotFoundError(f"run {job_id} is in none of {[str(r) for r in roots]}")


def _read_events(path: Path) -> list[dict[str, Any]]:
    """Events of a log; a cut last line (a run still writing) is skipped."""
    out = []
    with assert_not_sealed(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def _iter_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Rows of a ``rows.jsonl.gz``; stops at a cut end (a run still writing)."""
    try:
        with gzip.open(assert_not_sealed(path), "rt", encoding="utf-8") as handle:
            for line in handle:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    return
    except (EOFError, zlib.error, OSError):
        return


def row_entity(values: dict[str, Any]) -> str:
    """The machine a row belongs to ("line" for rows of no machine)."""
    return next((values[k] for k in ENTITY_KEYS if values.get(k)), "line")


def sample_rows(path: Path, arm: str, max_rows: int = MAX_SAMPLE_ROWS) -> dict:
    """At most ``max_rows`` rows per machine and source, spread evenly in time order
    (the run export's ``data_samples``), read in two passes to keep memory small."""
    counts: Counter = Counter()
    for row in _iter_rows(path):
        if row.get("arm") == arm:
            counts[(row_entity(row), row.get("source"))] += 1
    keep = {}
    for key, n in counts.items():
        k = min(max_rows, n)
        keep[key] = {round(i * (n - 1) / (k - 1)) for i in range(k)} if k > 1 else {0}
    seen: Counter = Counter()
    out: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for row in _iter_rows(path):
        if row.get("arm") != arm:
            continue
        key = (row_entity(row), row.get("source"))
        if key not in counts or seen[key] >= counts[key]:
            continue  # rows written after the first pass
        if seen[key] in keep[key]:
            values = {
                k: v for k, v in row.items() if k not in ("arm", "source", "known_at_h")
            }
            out[key[0]][str(key[1])].append(
                {"t_h": row.get("known_at_h"), "values": values}
            )
        seen[key] += 1
    return {e: dict(s) for e, s in out.items()}


def load_run(src: Path) -> dict[str, Any]:
    """Everything the page uses from one run folder (or a bare ``explorer_run.json``).

    Returns:
        ``run_id``, ``meta`` (the run's header facts), ``events``, ``score`` (or
        None), ``truth``, ``money_note``, ``record`` (its own settings record, or
        None), ``config``, ``samples``, ``model_claims`` (the export's, or None) and
        ``status`` (``scored``, ``running`` or ``stopped``).
    """
    src = assert_not_sealed(src)
    if not src.exists():
        raise FileNotFoundError(f"Run path does not exist: {src}")
    folder = src.parent if src.is_file() else src
    export = src if src.is_file() else src / "explorer_run.json"
    prov_f = folder / "provenance.json"
    provenance = (
        json.loads(prov_f.read_text(encoding="utf-8"))
        if not src.is_file() and prov_f.is_file()
        else {}
    )
    if export.is_file():
        doc = json.loads(assert_not_sealed(export).read_text(encoding="utf-8"))
        if doc.get("schema") != "explorer_run/2":
            raise ValueError(f"{export.name}: schema {doc.get('schema')!r}")
        meta = dict(doc.get("meta") or {})
        out = {
            "events": list(doc.get("events") or []),
            "score": doc.get("score"),
            "truth": doc.get("truth") or {},
            "money_note": doc.get("money_note"),
            "record": doc.get("inputs"),
            "samples": doc.get("data_samples") or {},
            "model_claims": doc.get("model_claims"),
            "entities": list(doc.get("entities") or []),
        }
    else:
        if not prov_f.is_file():
            raise FileNotFoundError(f"Missing provenance.json in {folder}")
        events = _read_events(folder / "events.jsonl")
        score_f = folder / "score.json"
        result = json.loads(score_f.read_text()) if score_f.is_file() else {}
        job = provenance.get("config", {}).get("run", {}).get("job", {})
        meta = {
            "run_id": provenance.get("job_id") or folder.name,
            "arms": job.get("arms") or [],
            "scenario": job.get("scenario"),
            "seed": job.get("seed"),
            "days": job.get("days"),
            "count_from_h": provenance.get("count_from_h"),
            "continued_from": provenance.get("continued_from"),
            "code_version": provenance.get("code_version"),
            "resumed_from": provenance.get("resumed_from"),
            "resumed_at_h": provenance.get("resumed_at_h"),
            "code_versions": provenance.get("code_versions"),
        }
        rows = folder / "rows.jsonl.gz"
        arm = "agents" if "agents" in meta["arms"] else (meta["arms"] or ["agents"])[0]
        out = {
            "events": events,
            "score": result.get("score"),
            "truth": result.get("truth") or {},
            "money_note": result.get("money_note"),
            "record": None,
            "samples": sample_rows(rows, arm) if rows.is_file() else {},
            "model_claims": None,
            "entities": next(
                (
                    e["data"]["entities"]
                    for e in events
                    if e.get("kind") == "start" and isinstance(e.get("data"), dict)
                ),
                [],
            ),
        }
    for key in ("resumed_from", "resumed_at_h", "code_versions"):
        meta.setdefault(key, provenance.get(key))
    status = "scored" if isinstance(out["score"], dict) else "running"
    if status == "running" and (folder / "stopped.json").is_file():
        status = "stopped"
    return out | {
        "run_id": str(meta.get("run_id") or folder.name),
        "meta": meta,
        "config": provenance.get("config") or {},
        "status": status,
        "folder": folder,
    }


def carried_history(
    run: dict[str, Any], roots: Sequence[Path], depth: int = 12
) -> dict[tuple[str, Any], dict[str, Any]]:
    """Where each carried claim really started: its registration hour and the checks
    it had in the blocks before, found by walking the ``continued_from`` chain.

    Returns:
        (arm, claim id) -> ``{"t_h", "run_id", "checks": [check data with t_h]}``;
        a claim whose earlier block is in no root is missing.
    """
    want = {
        (e.get("arm"), e["data"].get("claim_id"))
        for e in run["events"]
        if e.get("kind") == "claim" and (e.get("data") or {}).get("carried")
    }
    found: dict[tuple[str, Any], dict[str, Any]] = {}
    earlier_checks: dict[tuple[str, Any], list] = defaultdict(list)
    prev = run["meta"].get("continued_from")
    while want and prev and depth > 0:
        depth -= 1
        try:
            block = load_run(find_run(str(prev), roots))
        except (FileNotFoundError, ValueError):
            break
        first: dict[tuple[str, Any], float] = {}
        checks: dict[tuple[str, Any], list] = defaultdict(list)
        for e in block["events"]:
            d = e.get("data") or {}
            key = (e.get("arm"), d.get("claim_id"))
            if key not in want:
                continue
            if e.get("kind") == "claim" and not d.get("carried"):
                first.setdefault(key, float(e["t_h"]))
            elif e.get("kind") == "check":
                checks[key].append(d | {"t_h": e["t_h"]})
        for key in list(want):
            earlier_checks[key] = checks[key] + earlier_checks[key]
            if key in first:
                found[key] = {
                    "t_h": first[key],
                    "run_id": block["run_id"],
                    "checks": earlier_checks[key],
                }
                want.discard(key)
        prev = block["meta"].get("continued_from")
    return found


def _map_event_to_mark(
    idx: int,
    ev: dict[str, Any],
    req_entities: dict[tuple[str, Any], str],
    carried: dict[tuple[str, Any], dict[str, Any]],
    known: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], list[tuple[str, float, float]]]:
    """One event as a mark, plus its machine bands (band key, start h, end h). A
    wake's trips name a machine only when it is one of the run's ``known`` machines
    (some name a monitor by number)."""
    arm = str(ev.get("arm") or "default")
    kind, t_h = str(ev.get("kind") or "event"), float(ev.get("t_h", 0.0))
    src = str(ev.get("source") or "system")
    d = ev["data"] if isinstance(ev.get("data"), dict) else {"value": ev.get("data")}
    actor = str(d.get("role") or d.get("by") or d.get("stream") or src or "system")
    eids = d.get("entity_ids") if isinstance(d.get("entity_ids"), list) else []
    trips = d.get("trips") if isinstance(d.get("trips"), list) else []
    eid = (
        d.get("entity_id")
        or (eids[0] if eids else None)
        or (req_entities.get((arm, d["request_id"])) if "request_id" in d else None)
        or next((str(x) for x in trips if str(x) in known), None)
    )
    lane, tone, shape, routine = EVENT_BASE.get(
        kind, ("reasoning", "plain", "chip", False)
    )
    label, summary, code, bands = humanize_key(kind), "", None, []
    fields: dict[str, Any] = dict(d)

    if kind == "start":
        n_e = len(d.get("entities") or [])
        label, summary, fields = "Run start", f"{n_e} machines.", {"machines": n_e}
    elif kind == "step":
        rmap = d.get("rows") if isinstance(d.get("rows"), dict) else {}
        tot = sum(int(v) for v in rmap.values() if isinstance(v, int | float))
        label, summary = f"Step ({tot} rows)", f"{tot} rows became known."
        fields = {"total_rows": tot, "rows": rmap}
    elif kind == "wake":
        why = str(d.get("why") or "shift")
        tone, label = ("strong" if why == "trip" else "plain"), f"Wake ({why})"
        summary = str(d.get("findings") or f"Agent wake ({why})")[:360]
    elif kind == "llm_call":
        label = f"LLM ({d.get('role', 'agent')})"
        summary = f"{d.get('model', 'llm')} · {d.get('reply_tokens', 0)} tok"
    elif kind == "tool_call":
        p_args = _safe_parse_args(d.get("args"))
        arg_e = p_args.get("entity_id")
        eid = eid or (arg_e if isinstance(arg_e, str) else None)
        tool, res = str(d.get("tool") or "tool"), str(d.get("result") or "")
        is_err = res in ("error", "invalid", "timeout") or bool(d.get("error"))
        tone = "warn" if is_err else (res if res in ("strong", "weak") else "plain")
        shape, label = ("triangle" if is_err else "chip"), f"{actor}: {tool}"[:28]
        if d.get("out"):
            out = str(d["out"])
            code = out[:CODE_CUT] + (
                f"\n… cut: first {CODE_CUT:,} of {len(out):,} characters"
                if len(out) > CODE_CUT
                else ""
            )
        fields = {k: v for k, v in d.items() if k not in ("out", "args")}
        fields["parsed_args"] = p_args
        summary = f"Tool {tool} ({res or 'done'})" + (f" on {eid}" if eid else "")
    elif kind == "claim":
        found = model_kind(d)
        if d.get("carried"):
            real = carried.get((arm, d.get("claim_id")))
            kind, routine, shape, tone = "claim_carried", True, "tick", "muted"
            label = f"Carried claim #{d.get('claim_id')}"
            summary = (
                f"Registered at {real['t_h']:.1f} h in run {real['run_id']}; "
                "carried into this block."
                if real
                else "Registered in an earlier block (that run is not available)."
            )
        else:
            label = f"{'Model claim' if found else 'Claim'} #{d.get('claim_id')}"
            summary = str(d.get("words") or label)
        if found:
            fields["model_kind"] = found[0] + (f": {found[1]}" if found[1] else "")
    elif kind == "review":
        dec = str(d.get("decision") or "keep")
        lane, tone = "decisions", ("plain" if dec == "keep" else "muted")
        label = f"Review #{d.get('claim_id')}: {dec}"
        summary = str(d.get("reason") or label)
    elif kind == "check":
        dec, ev_n = str(d.get("decision") or "open"), _num(d.get("e_value"))
        lane = "evidence"
        tone = (
            "good"
            if dec == "accept"
            else (
                "muted"
                if dec == "reject"
                else ("strong" if (ev_n or 0) >= 10 else "weak")
            )
        )
        etxt = f"{ev_n:.1f}" if ev_n is not None else "?"
        label = f"Check #{d.get('claim_id')} ({dec})"
        summary = f"{label} · e={etxt} vs {d.get('threshold')}"
    elif kind == "leads":
        rk = d.get("ranked") if isinstance(d.get("ranked"), list) else []
        top = rk[0] if rk and isinstance(rk[0], dict) else {}
        eid, label = eid or top.get("entity_id"), f"Leads ({len(rk)})"
        war = _num(top.get("wafers_at_risk"))
        wtxt = f"{war:.1f}" if war is not None else "–"
        summary = f"Top lead: {eid or 'none'} ({wtxt} at risk)" if rk else "No leads"
    elif kind == "request":
        rkind, rid = str(d.get("kind") or "inspect"), d.get("request_id")
        if rid is not None and eid:
            req_entities[(arm, rid)] = str(eid)
        lane, shape = "decisions", "chevron"
        tone = {"metrology": "info", "inspect": "strong"}.get(rkind, "plain")
        label = f"{humanize_key(rkind)} request #{rid}"
        summary = f"{humanize_key(rkind)} request #{rid}" + (
            f" on {eid}" if eid else ""
        )
    elif kind == "inspection":
        end_v = _num(d.get("done_h"))
        lane, shape, tone = "outcomes", "chevron", "plain"
        label = f"Inspect #{d.get('request_id')}"
        summary = f"Inspection on {eid or 'machine'} until {end_v} h"
        if end_v is not None and end_v > t_h:
            bands.append(("inspection", t_h, end_v))
    elif kind == "action":
        akind, end_v = str(d.get("kind") or "action"), _num(d.get("until_h"))
        lane, shape, tone = "outcomes", "chevron", "plain"
        label = humanize_key(akind)
        summary = f"{label} on {eid or 'machine'}" + (
            f" until {end_v:.1f} h" if end_v is not None else ""
        )
        if akind in BANDS and end_v is not None and end_v > t_h:
            bands.append((akind, t_h, end_v))
    elif kind == "verdict":
        found_it = str(d.get("verdict")) == FAULT_FOUND
        lane, shape = "outcomes", "diamond"
        tone = "good" if found_it else "wrong"
        label = "Fault found" if found_it else "Wrong inspection"
        summary = (
            f"{label} on {eid or 'machine'} ({humanize_key(str(d.get('verdict')))})"
        )
    elif kind == "alarm":
        zv = _num(d.get("z"))
        ztxt = f" z={zv:.1f}" if zv is not None else ""
        label, summary = f"Alarm{ztxt}", f"{d.get('rule', 'Alarm')} on {eid}{ztxt}"
    elif kind in ("monitor_built", "monitor_trip"):
        mid_n = d.get("monitor_id")
        label = f"Monitor #{mid_n}" if kind == "monitor_built" else f"Trip M{mid_n}"
        summary = f"{label} on {eid or d.get('entity_ids')}: {d.get('rule', '')}"
    elif kind == "gpu_fit":
        ok, gname = bool(d.get("ok", True)), str(d.get("gpu") or "GPU")
        lane, (tone, shape) = (
            "monitors",
            (("info", "chip") if ok else ("warn", "triangle")),
        )
        label = "GPU fit" if ok else "GPU fit error"
        summary = (
            f"A claim's fit ran on the GPU ({gname}, {d.get('wall_s')} s); "
            "the claim's model kind says what it fitted."
            if ok
            else f"Error: {d.get('error')}"
        )
        code = str(d["error"]) if d.get("error") else None
    elif kind == "gpu_versions":
        label = "GPU packages"
        summary = f"Pinned: {d.get('pinned')}, fixed: {d.get('fixed')}"
    elif kind == "wm_fit":
        mn = d.get("model", "WM")
        label, summary = (
            f"Fit {mn}",
            f"{mn} {d.get('status', 'fit')} ({d.get('seconds')} s)",
        )
    elif kind == "library_promotion":
        label = f"Promoted #{d.get('claim_id')}"
        summary = f"Promoted {d.get('script')} from claim #{d.get('claim_id')}"
        code = str(d["code"]) if d.get("code") else None
    elif kind == "threshold":
        label, summary = "α update", str(d.get("reason") or "Updated threshold α")
    elif kind == "compact":
        ok = bool(d.get("ok", True))
        tone, shape, routine = (
            ("muted", "tick", True) if ok else ("warn", "triangle", False)
        )
        label = f"Compact ({d.get('role', 'ctx')})"
        summary = f"Tokens {d.get('tokens_before')} -> {d.get('tokens_after')}"
    elif kind == "case_recall":
        lines = d.get("lines") or []
        label, summary = f"Recall ({len(lines)})", "; ".join(str(x) for x in lines[:2])
    elif kind == "case_write":
        label = f"Case #{d.get('claim_id')}"
        summary = f"Saved case on {eid}: {d.get('verdict')}"
    elif kind in ("error", "budget", "quota_pause"):
        lane, tone, shape = "system", "warn", "triangle"
        if kind == "error":
            err_s = str(d.get("error") or d.get("traceback") or "Guard error")
            label = f"Error: {d.get('tool', 'guard')}"[:26]
            summary, code = (err_s.splitlines()[0][:220] if err_s else "Error"), err_s
        elif kind == "budget":
            routine, label = True, "Budget cap"
            summary = f"Refused: {d.get('refused', 'limit')}"
        else:
            label = f"Quota pause ({d.get('bucket', 'api')})"
            summary = f"Paused 5h={d.get('used_5h')} wk={d.get('used_weekly')}"
    elif kind == "quota_resume":
        label = "Quota resume"
        summary = f"Resumed 5h={d.get('used_5h')} wk={d.get('used_weekly')}"
    elif kind == "lead_dropped":
        # A human-arm lead that waited past the lead window for its engineer
        waited, actor, label = _num(d.get("waited_h")), src, "Lead dropped"
        wtxt = f" after {waited:.0f} h" if waited is not None else ""
        summary = f"Lead on {eid or 'machine'} dropped{wtxt} waiting for its engineer"
    else:
        lane, tone, shape = ("evidence" if eid else "reasoning"), "plain", "pill"
        label = humanize_key(kind)[:28]
        summary = f"{label} by {actor}" + (f" on {eid}" if eid else "")

    mk = _rec(
        "id,arm,t_h,wall,track_id,lane,actor,category,tone,shape,label,"
        "summary,parent_id,routine,fields,code,mini_series,chart_ref,_raw_data",
        f"m_{idx}",
        arm,
        t_h,
        str(ev["wall_utc"]) if ev.get("wall_utc") else None,
        str(eid) if eid else None,
        lane,
        actor,
        kind,
        tone,
        shape,
        label,
        summary,
        None,
        routine,
        fields,
        code,
        None,
        None,
        d,
    )
    return mk, bands


def _wire_causal_chains(marks: list[dict[str, Any]]) -> None:
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for mark in marks:
        by_arm[mark["arm"]].append(mark)

    for arm_marks in by_arm.values():
        c_tip: dict[Any, str] = {}
        r_tip: dict[Any, str] = {}
        m_built: dict[Any, str] = {}
        m_trip: dict[Any, str] = {}
        alerts: dict[str, str] = {}
        leads_c: dict[Any, str] = {}
        w_batch: list[dict[str, Any]] = []
        c_in_tool: list[dict[str, Any]] = []
        gpu_id: str | None = None

        for m in arm_marks:
            kind, d, mid, ent = m["category"], m["_raw_data"], m["id"], m["track_id"]
            if kind in ("alarm", "monitor_trip"):
                if kind == "monitor_trip" and d.get("monitor_id") in m_built:
                    m["parent_id"] = m_built[d["monitor_id"]]
                    m_trip[d["monitor_id"]] = mid
                if ent:
                    alerts[ent] = mid
            elif kind in ("case_recall", "llm_call", "compact"):
                w_batch.append(m)
            elif kind == "gpu_fit":
                gpu_id = mid
                w_batch.append(m)
            elif kind == "claim_carried":
                if d.get("claim_id") is not None:
                    c_tip[d["claim_id"]] = mid
            elif kind == "claim":
                m["parent_id"] = gpu_id or (alerts.get(ent) if ent else None)
                if d.get("claim_id") is not None:
                    c_tip[d["claim_id"]] = mid
                c_in_tool.append(m)
                w_batch.append(m)
            elif kind == "tool_call":
                w_batch.append(m)
                for cm in c_in_tool:
                    if cm["parent_id"] is None or cm["parent_id"] in alerts.values():
                        cm["parent_id"] = mid
                    elif gpu_id and cm["parent_id"] == gpu_id:
                        for wm in w_batch:
                            if wm["id"] == gpu_id:
                                wm["parent_id"] = mid
                c_in_tool.clear()
                gpu_id = None
            elif kind == "wake":
                trips = d.get("trips") if isinstance(d.get("trips"), list) else []
                if trips and str(trips[0]) in alerts:
                    m["parent_id"] = alerts[str(trips[0])]
                for wm in w_batch:
                    if wm["parent_id"] is None and wm["id"] != mid:
                        wm["parent_id"] = mid
                w_batch.clear()
                c_in_tool.clear()
                gpu_id = None
            elif kind in ("review", "check") and d.get("claim_id") in c_tip:
                m["parent_id"] = c_tip[d["claim_id"]]
                c_tip[d["claim_id"]] = mid
            elif (
                kind in ("library_promotion", "case_write")
                and d.get("claim_id") in c_tip
            ):
                m["parent_id"] = c_tip[d["claim_id"]]
            elif kind == "leads":
                rk = d.get("ranked") if isinstance(d.get("ranked"), list) else []
                cid = rk[0].get("claim_id") if rk and isinstance(rk[0], dict) else None
                if cid in c_tip:
                    m["parent_id"] = c_tip[cid]
                    leads_c[cid] = mid
            elif kind == "request":
                rid, cid, mon_id = (
                    d.get("request_id"),
                    d.get("claim_id"),
                    d.get("monitor_id"),
                )
                m["parent_id"] = (
                    leads_c.get(cid)
                    or c_tip.get(cid)
                    or m_trip.get(mon_id)
                    or (alerts.get(ent) if ent else None)
                )
                if rid is not None:
                    r_tip[rid] = mid
            elif (
                kind in ("inspection", "action", "verdict")
                and d.get("request_id") in r_tip
            ):
                m["parent_id"] = r_tip[d["request_id"]]
                if kind in ("inspection", "verdict"):
                    r_tip[d["request_id"]] = mid
            elif kind == "monitor_built":
                if d.get("request_id") in r_tip:
                    m["parent_id"] = r_tip[d["request_id"]]
                if d.get("monitor_id") is not None:
                    m_built[d["monitor_id"]] = mid


def _chart_for(words: str, entity: str | None, samples: dict) -> dict | None:
    """A claim's data chart: its column on its machine, from the sampled rows."""
    found = _CLAIM_WORDS_RE.fullmatch(words or "")
    if not found or not entity:
        return None
    column = found[1]
    has = any(
        column in (r.get("values") or {})
        for rows in (samples.get(entity) or {}).values()
        for r in rows
    )
    if not has:
        return None
    return {
        "track_id": entity,
        "key": column,
        "title": f"{column} on {entity} (sampled rows)",
        "marker_t_h": float(found[3]),
        "marker_label": "since",
    }


def _build_arm_ledgers(
    arm_name: str,
    arm_marks: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    tracks_map: dict[str, dict[str, Any]],
    checker_cfg: dict[str, Any] | None,
    carried: dict[tuple[str, Any], dict[str, Any]],
    samples: dict,
) -> list[dict[str, Any]]:
    claims_st: dict[Any, dict[str, Any]] = {}
    for m in arm_marks:
        d, cid = m["_raw_data"], m["_raw_data"].get("claim_id")
        if m["category"] in ("claim", "claim_carried") and cid not in claims_st:
            if cid is None:
                continue
            real = (
                carried.get((arm_name, cid))
                if m["category"] == "claim_carried"
                else None
            )
            words = str(d.get("words") or "")
            mt = _CLAIM_WORDS_RE.fullmatch(words)
            col_s = f"{mt[1]} {'↑' if mt[2] == 'up' else '↓'}" if mt else words[:48]
            windows = [
                _check_window(c)
                for c in (real["checks"] if real else [])
                if _check_window(c)
            ]
            claims_st[cid] = {
                "mark": m,
                "by": str(d.get("role") or m["actor"]),
                "entity": str(d.get("entity_id") or m["track_id"] or "–"),
                "col": col_s or "claim",
                "t_h": real["t_h"]
                if real
                else (None if m["category"] == "claim_carried" else m["t_h"]),
                "carried": m["category"] == "claim_carried",
                "null_n": int(d.get("null_n") or 0),
                "e": max((w["e_cum"] for w in windows), default=1.0)
                if windows
                else 1.0,
                "peak_e": max((w["e_cum"] for w in windows), default=1.0),
                "windows": windows,
                "status": "open",
                "why": "",
                "model": model_kind(d),
                "words": words,
            }
        elif m["category"] == "check" and cid in claims_st:
            cs, wrec = claims_st[cid], _check_window(d | {"t_h": m["t_h"]})
            if wrec:
                cs["windows"].append(wrec)
                cs["e"], cs["peak_e"] = wrec["e_cum"], max(cs["peak_e"], wrec["e_cum"])
            if d.get("decision") in ("accept", "reject"):
                cs["status"] = "accepted" if d["decision"] == "accept" else "rejected"
        elif (
            m["category"] == "review"
            and cid in claims_st
            and d.get("decision") == "reject"
        ):
            claims_st[cid]["status"], claims_st[cid]["why"] = "rejected", "critic"

    run_bars = [w["thr"] for cs in claims_st.values() for w in cs["windows"][-1:]]
    run_bars = [b for b in run_bars if b]
    run_new = any("null_n" in w for cs in claims_st.values() for w in cs["windows"])
    claim_rows: list[dict[str, Any]] = []
    for cid, cs in sorted(claims_st.items(), key=lambda kv: (str(type(kv[0])), kv[0])):
        st, start = cs["status"], cs["t_h"]
        reach = bar = exp_h = None
        if checker_cfg and start is not None:
            reach, bar, exp_h = claim_reach(
                cs["windows"],
                start,
                cs["null_n"],
                checker_cfg,
                new=run_new,
                default_bar=run_bars[-1] if run_bars else None,
            )
        short = reach is not None and bar is not None and reach < bar
        gate = f"{st} ({cs['why']})" if cs["why"] else st
        gate += " · short" if st == "open" and short else ""
        tone = {"accepted": "good", "rejected": "muted"}.get(st, "weak")
        pts = ([[start, 1.0]] if start is not None else []) + [
            [w["t_h"], w["e_cum"]] for w in cs["windows"]
        ]
        ms = (
            _rec(
                "label,unit,threshold,threshold_label,points",
                f"Claim #{cid} evidence (e)",
                "e",
                bar,
                f"bar {bar:.0f}" if bar else "bar",
                pts,
            )
            if pts
            else None
        )
        chart = _chart_for(cs["words"], cs["entity"], samples)
        cs["mark"]["mini_series"], cs["mark"]["chart_ref"] = ms, chart
        for m in arm_marks:
            if m["category"] == "check" and m["_raw_data"].get("claim_id") == cid:
                m["mini_series"] = ms
        mk = cs["model"]
        model_s = "–" if mk is None else mk[0] + (f": {mk[1]}" if mk[1] else "")
        if start is None:
            start_s = "earlier block"
        else:
            start_s = f"{start:.1f}" + (" (carried)" if cs["carried"] else "")
        cells = _rec(
            "id,t_h,by,entity,metric,model,windows,peak_e,reach_bar,gate,expires",
            cid,
            start_s,
            cs["by"],
            cs["entity"],
            cs["col"],
            model_s,
            len(cs["windows"]),
            f"{cs['peak_e']:.2f}",
            f"{reach:.1f} / {bar:.0f}" if reach is not None else "–",
            gate,
            f"{exp_h:.0f}" if exp_h is not None and st == "open" else "–",
        )
        flds = {
            "Registered (h)": start_s,
            "Model": model_s,
            "Reach / bar": cells["reach_bar"],
            "Expires (h)": cells["expires"],
            "Words": cs["words"],
        }
        claim_rows.append(
            _row(
                f"cl_{arm_name}_{cid}",
                tone,
                cells,
                f"Claim #{cid} on {cs['entity']}: {gate}.",
                flds,
                start if start is not None else cs["mark"]["t_h"],
                cs["entity"] if cs["entity"] != "–" else None,
                ms=ms,
                chart=chart,
            )
        )

    v_by_req = {
        m["_raw_data"].get("request_id"): m
        for m in arm_marks
        if m["category"] == "verdict" and m["_raw_data"].get("request_id") is not None
    }
    lead_rows = []
    for m in (x for x in arm_marks if x["category"] == "request"):
        d, rid = m["_raw_data"], m["_raw_data"].get("request_id")
        rkind = str(d.get("kind") or "inspect")
        vm = v_by_req.get(rid)
        if vm:
            found_it = vm["_raw_data"].get("verdict") == FAULT_FOUND
            outcome, tone = (
                ("Fault found", "good") if found_it else ("Wrong inspection", "wrong")
            )
        elif rkind == "metrology":
            outcome, tone = "Measured", "info"
        else:
            outcome, tone = "No verdict", "plain"
        ent_s = m["track_id"] or (vm["track_id"] if vm else "–")
        war = _num(d.get("wafers_at_risk"))
        cells = _rec(
            "req_id,t_h,kind,entity,stream,risk,hold,outcome",
            rid if rid is not None else "–",
            f"{m['t_h']:.1f}",
            rkind,
            ent_s or "–",
            str(d.get("stream") or m["actor"]),
            f"{war:.1f}" if war is not None else "–",
            "yes" if d.get("hold") else "no",
            outcome,
        )
        lead_rows.append(
            _row(
                f"req_{arm_name}_{rid}_{m['id']}",
                tone,
                cells,
                m["summary"],
                m["fields"],
                m["t_h"],
                ent_s if ent_s and ent_s != "–" else None,
            )
        )

    fit_kinds = {
        "gpu_fit",
        "gpu_versions",
        "wm_fit",
        "monitor_built",
        "monitor_trip",
        "library_promotion",
    }
    fit_rows = []
    for m in (x for x in arm_marks if x["category"] in fit_kinds):
        d = m["_raw_data"]
        tgt = m["track_id"] or d.get("gpu") or d.get("model") or d.get("script") or "–"
        dur = _num(d.get("wall_s")) or _num(d.get("seconds"))
        cells = _rec(
            "t_h,kind,target,label,metric,detail",
            f"{m['t_h']:.1f}",
            humanize_key(m["category"]),
            str(tgt),
            m["label"],
            f"{dur:.1f}" if dur is not None else "–",
            m["summary"][:96],
        )
        fit_rows.append(
            _row(
                f"mod_{m['id']}",
                m["tone"],
                cells,
                m["summary"],
                m["fields"],
                m["t_h"],
                m["track_id"],
                code=m["code"],
            )
        )

    counts = model_claim_counts(
        [
            {"kind": "claim", "data": m["_raw_data"]}
            for m in arm_marks
            if m["category"] == "claim"
        ]
    )
    kind_rows = []
    for kind, cls, n in [
        *(("learned", c, n) for c, n in sorted(counts["learned"].items())),
        ("statistic", None, counts["statistic"]),
        ("unknown (before task 050)", None, counts["unknown"]),
    ]:
        if n:
            cells = _rec("kind,cls,n", kind, cls or "–", n)
            kind_rows.append(
                _row(
                    f"mk_{arm_name}_{kind}_{cls}", "plain", cells, f"{n} {kind}", cells
                )
            )
    on_gpu, on_vm = counts["fitted_on_gpu"], counts["fitted_on_vm"]
    gpu_vm = f"fits: {on_gpu} on the GPU, {on_vm} on the VM"

    ent_rows = []
    for tid, trk in sorted(tracks_map.items(), key=lambda kv: kv[1]["order"]):
        tm = [m for m in arm_marks if m["track_id"] == tid]
        tsp = [s for s in spans if s["track_id"] == tid and s["arm"] in (arm_name, "*")]
        cm = Counter(m["category"] for m in tm)
        found_n = sum(
            m["category"] == "verdict" and m["_raw_data"].get("verdict") == FAULT_FOUND
            for m in tm
        )
        has_f = any(s["tone"] == "fault" for s in tsp)
        tone = (
            "fault"
            if has_f and not found_n
            else ("good" if found_n else ("strong" if cm["claim"] else "plain"))
        )
        cells = _rec(
            "entity,group,alarms,claims,inspections,found,wrong",
            trk["label"],
            trk["group_label"],
            cm["alarm"] + cm["monitor_trip"],
            cm["claim"],
            cm["inspection"],
            found_n,
            cm["verdict"] - found_n,
        )
        ent_rows.append(
            _row(
                f"ent_{arm_name}_{tid}",
                tone,
                cells,
                f"{trk['label']}: {len(tm)} events.",
                dict(cm) | {"entity_id": tid},
                min((m["t_h"] for m in tm), default=None),
                tid,
            )
        )

    reach_note = "" if checker_cfg else " No checker settings recorded: no reach."
    return [
        _tbl(
            f"claims_{arm_name}",
            "ledger",
            arm_name,
            "Claims",
            "Click a claim for its evidence curve and data." + reach_note,
            "id:#:right|t_h:Registered (h):right|by:Role:left|entity:Machine:left|"
            "metric:Signal:left|model:Model:left|windows:Checks:right|"
            "peak_e:Peak e:right|reach_bar:Reach / bar:right|gate:Status:left|"
            "expires:Expires (h):right",
            claim_rows,
        ),
        _tbl(
            f"models_{arm_name}",
            "ledger",
            arm_name,
            "Model claims by kind",
            f"Claims with a fitted model, by kind; {gpu_vm}.",
            "kind:Kind:left|cls:Class:left|n:Claims:right",
            kind_rows,
        ),
        _tbl(
            f"leads_{arm_name}",
            "ledger",
            arm_name,
            "Requests & verdicts",
            "Measurements, inspections and the engineer's verdicts.",
            "req_id:#:right|t_h:Time (h):right|kind:Kind:left|entity:Machine:left|"
            "stream:From:left|risk:At risk:right|hold:Hold:center|outcome:Outcome:left",
            lead_rows,
        ),
        _tbl(
            f"fits_{arm_name}",
            "ledger",
            arm_name,
            "Monitors & fits",
            "World-model fits, GPU fits, monitors and promoted tools.",
            "t_h:Time (h):right|kind:Event:left|target:Target:left|label:Label:left|"
            "metric:Seconds:right|detail:Summary:left",
            fit_rows,
        ),
        _tbl(
            f"entities_{arm_name}",
            "ledger",
            arm_name,
            "Machines",
            "Events per machine.",
            "entity:Machine:left|group:Group:left|alarms:Alarms:right|"
            "claims:Claims:right|inspections:Insp:right|found:Found:right|"
            "wrong:Wrong:right",
            ent_rows,
        ),
    ]


def _check_window(d: dict[str, Any]) -> dict[str, Any] | None:
    """One check as a reach window: start ``a``, end ``b``, cumulative e, bar."""
    e_cum = _num(d.get("e_value"))
    if e_cum is None:
        return None
    t_h = float(d.get("t_h") or 0.0)
    w = {
        "t_h": t_h,
        "a": float(_num(d.get("window_start_h")) or t_h),
        "b": float(_num(d.get("window_end_h")) or t_h),
        "e_cum": e_cum,
        "thr": _num(d.get("threshold")),
    }
    if isinstance(d.get("null_n"), int):
        w["null_n"] = d["null_n"]
    return w


def _scorecard(
    score: dict[str, Any],
    truth: dict[str, Any],
    money_note: dict[str, Any] | None,
    arms: list[str],
    t0: float,
    t1: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """The outcome table (the scorer's numbers, per fault and in dollars), the faults'
    bands per arm, and the counted-wafers curve per arm."""
    ref_arm = str(
        truth.get("arm") or ("status_quo" if "status_quo" in score else arms[0])
    )
    wafer_usd = _num((money_note or {}).get("wafer_cost_usd"))
    n_faults = max((len(s.get("windows") or []) for s in score.values()), default=0)
    rows, spans, series = [], [], []
    for arm in [a for a in arms if isinstance(score.get(a), dict)]:
        s = score[arm]
        wins, dets = s.get("windows") or [], s.get("detected") or []
        early, wafers = s.get("ended_early") or [], s.get("wafers") or []
        per_fault, total, where = {}, 0, {}
        for i in range(n_faults):
            win = wins[i] if i < len(wins) else None
            if not isinstance(win, dict):
                per_fault[f"f{i}"] = "–"
                continue
            n = wafers[i] if i < len(wafers) else win.get("counted")
            unit = "readings" if win.get("count_kind") == "reading" else "wafers"
            total += int(n or 0) if unit == "wafers" else 0
            word = (
                "caught"
                if i < len(dets) and dets[i]
                else ("ended early" if i < len(early) and early[i] else "missed")
            )
            per_fault[f"f{i}"] = f"{n} {'' if unit == 'wafers' else 'readings '}{word}"
            on = ", ".join(str(e) for e in win.get("entity_ids") or []) or "–"
            where[f"Fault {i + 1} ({on})"] = f"{n} {unit} counted, {word}"
            for eid in win.get("entity_ids") or [None]:
                trk = str(eid) if eid else None
                onset, hit = _num(win.get("onset_h")), _num(win.get("first_hit_h"))
                start, stop = _num(win.get("start_h")), _num(win.get("stop_h")) or t1
                about = f"Fault {i + 1} on {eid}: {n} {unit} counted, {word}"
                if onset is not None and hit is not None and hit > onset:
                    spans.append(
                        _span(
                            f"armed_{arm}_{i}_{eid}",
                            arm,
                            trk,
                            "armed",
                            onset,
                            hit,
                            about,
                        )
                    )
                if start is not None:
                    spans.append(
                        _span(
                            f"fault_{arm}_{i}_{eid}",
                            arm,
                            trk,
                            "counting",
                            start,
                            max(stop, start),
                            about,
                        )
                    )
        sv = s.get("saving") if isinstance(s.get("saving"), dict) else {}
        detail: dict[str, Any] = dict(where)
        tags = []
        if sv.get("reference"):
            money = "reference"
            cost = sv.get("cost") or {}
            detail["Cost over all faults"] = (
                f"{usd(cost.get('low'))} to {usd(cost.get('high'))}"
            )
        elif isinstance(sv.get("saved"), dict):
            saved = sv["saved"]
            money = usd_range(saved["low"], saved["high"])
            each = (
                f"at {usd(wafer_usd)} a wafer" if wafer_usd else "at the low wafer cost"
            )
            detail[f"Saved {each}"] = (
                f"{usd(saved['low'])} at low inspection cost, "
                f"{usd(saved['high'])} at high"
            )
            for w, low in sorted(
                (sv.get("grid") or {}).get("low", {}).items(),
                key=lambda kv: float(kv[0]),
            ):
                if wafer_usd is None or not math.isclose(float(w), wafer_usd):
                    high = (sv.get("grid") or {}).get("high", {}).get(w)
                    detail[f"At {usd(float(w))} a wafer"] = (
                        f"{usd(low)} at low, {usd(high)} at high"
                    )
            cost = sv.get("cost") or {}
            detail["Cost over all faults"] = (
                f"{usd(cost.get('low'))} to {usd(cost.get('high'))}"
            )
            if _num(sv.get("first_faults")) is not None:
                detail["First faults only"] = (
                    f"{usd(sv['first_faults'])} (inspections not charged)"
                )
            for cause, v in (sv.get("unearned") or {}).items():
                word, why = UNEARNED_WORDS.get(cause, (humanize_key(cause).lower(), ""))
                tags.append(word)
                detail[f"Not earned: {word}"] = f"{usd(v)} {why}".strip()
        else:
            money = "not priced"
            detail["Not priced"] = str(sv.get("why") or "no saving in the score")
        caught = sum(1 for d in dets if d)
        present = sum(1 for w in wins if w is not None)
        cells = {
            "arm": ARM_LABELS.get(arm, arm),
            "caught": f"{caught} / {present}",
            **per_fault,
            "wafers": total,
            "wrong": int(s.get("wrong_inspections") or 0),
            "false_leads": int(s.get("false_leads") or 0),
            "saved": money + (f" · {', '.join(tags)}" if tags else ""),
        }
        rows.append(
            _row(
                f"sc_{arm}",
                "muted" if arm == ref_arm else "plain",
                cells,
                f"{ARM_LABELS.get(arm, arm)}: $ saved",
                detail,
            )
        )
        series.append(
            _ser(
                f"wafers_{arm}",
                "*",
                "wafers",
                "Wafers counted (scorer)",
                "wafers",
                ARM_LABELS.get(arm, arm),
                "step",
                _cumulative_points(s.get("lost_t_h") or [], t0, t1),
                dash=ARM_DASH.get(arm, "solid"),
            )
        )
    each = f"{usd(wafer_usd)} a wafer" if wafer_usd else "the low wafer cost"
    fault_cols = "".join(f"f{i}:Fault {i + 1}:right|" for i in range(n_faults))
    table = _tbl(
        "scorecard",
        "timeline",
        "*",
        "Outcome",
        f"Scorer's counts. $ saved against waiting for sort at {each}, "
        "low to high inspection cost; click a row for detail.",
        f"arm:Arm:left|caught:Caught:right|{fault_cols}wafers:Wafers:right|"
        "wrong:Wrong insp.:right|false_leads:False leads:right|saved:$ saved:right",
        rows,
    )
    return table, spans, series


def _strips(events: list[dict], arm: str, t0: float, t1: float) -> list[dict[str, Any]]:
    """Rows that became known per hour, one strip per source (an arm's step events)."""
    n_bins = max(1, math.ceil(t1 - t0))
    by_src: dict[str, list[float]] = {}
    for e in events:
        if e.get("kind") != "step" or e.get("arm") != arm or _num(e.get("t_h")) is None:
            continue
        h = int(math.floor(float(e["t_h"]) - t0))
        for src, n in ((e.get("data") or {}).get("rows") or {}).items():
            if 0 <= h < n_bins and isinstance(n, int | float):
                by_src.setdefault(src, [0.0] * n_bins)[h] += n
    order = list(SOURCE_LABELS)
    return [
        {
            "id": f"rows_{arm}_{src}",
            "arm": arm,
            "label": SOURCE_LABELS.get(src, humanize_key(src)),
            "unit": "rows",
            "bin_h": 1.0,
            "t0_h": t0,
            "counts": counts,
        }
        for src, counts in sorted(
            by_src.items(),
            key=lambda kv: (order.index(kv[0]) if kv[0] in order else 99, kv[0]),
        )
    ]


def adapt_run(
    source_path: Path | str,
    *,
    meanings: dict[str, Any] | None = None,
    roots: Sequence[Path] = (),
) -> dict[str, Any]:
    """Convert an ``ai_semi`` run folder (or its ``explorer_run.json``) to a bundle.

    Args:
        source_path: A run folder, or a bare ``explorer_run.json``.
        meanings: ``viz_input_meanings.json`` of the repo (for the Inputs tab).
        roots: Run roots, to find the blocks a continued run's claims came from;
            also scrubbed from every string.

    Returns:
        Validated, path-scrubbed ``viz_bundle/1`` dictionary.

    Raises:
        PermissionError: If ``source_path`` references any sealed truth path segment.
        FileNotFoundError: If required run files do not exist.
        ValueError: An ``explorer_run.json`` of another schema.
    """
    run = load_run(Path(source_path))
    meanings = meanings or {}
    rmeta, events, cfg = run["meta"], run["events"], run["config"]
    run_id = run["run_id"]
    t0_h = float(rmeta.get("count_from_h") or 0.0)
    days = float(rmeta.get("days") or 21.0)
    horizon_h = max(
        t0_h + days * 24.0,
        max(
            (float(e["t_h"]) for e in events if _num(e.get("t_h")) is not None),
            default=0,
        ),
    )
    arms_order = [str(a) for a in (rmeta.get("arms") or []) if a and str(a).strip()]
    for a_s in [str(ev.get("arm") or "").strip() for ev in events] + list(
        run["score"] or ()
    ):
        if a_s and a_s not in arms_order:
            arms_order.append(a_s)
    arms_order = arms_order or ["agents"]
    default_arm = "agents" if "agents" in arms_order else arms_order[-1]

    tracks_map = {
        str(e["id"]): _format_entity_track(str(e["id"]), e.get("kind"), i)
        for i, e in enumerate(run["entities"] or [])
        if isinstance(e, dict) and e.get("id")
    }
    carried = carried_history(run, roots) if rmeta.get("continued_from") else {}
    known = frozenset(tracks_map)
    req_entities: dict[tuple[str, Any], str] = {}
    marks: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []
    for idx, ev in enumerate(events):
        if not isinstance(ev, dict) or _num(ev.get("t_h")) is None:
            continue
        mk, bands = _map_event_to_mark(idx, ev, req_entities, carried, known)
        marks.append(mk)
        for b_i, (band, a, z) in enumerate(bands):
            spans.append(
                _span(
                    f"sp_{idx}_{b_i}",
                    mk["arm"],
                    mk["track_id"],
                    band,
                    a,
                    z,
                    mk["summary"],
                )
            )
        if mk["track_id"]:
            tracks_map.setdefault(
                mk["track_id"],
                _format_entity_track(mk["track_id"], None, len(tracks_map)),
            )
    # Scheduled wet cleans and repairs come only from the released maintenance log.
    dur = {
        "wet_clean": _num(
            _setting(cfg, run["record"], "fab", "maintenance.wet_clean_duration_h")
        ),
        "repair": _num(
            _setting(cfg, run["record"], "fab", "maintenance.repair_duration_h")
        ),
    }
    for idx, ev in enumerate(events):
        if ev.get("kind") != "step" or not isinstance(ev.get("data"), dict):
            continue
        for mi in ev["data"].get("maintenance") or []:
            kind, meid = (mi or {}).get("kind"), (mi or {}).get("entity_id")
            mt_h = _num((mi or {}).get("t_h"))
            if kind not in dur or not meid or mt_h is None or not dur[kind]:
                continue
            arm = str(ev.get("arm") or "default")
            covered = any(
                s["arm"] == arm
                and s["track_id"] == meid
                and s["fields"]["kind"] == kind
                and s["start_h"] - 1e-6 <= mt_h <= s["end_h"] + 1e-6
                for s in spans
            )
            if not covered:
                tracks_map.setdefault(
                    meid, _format_entity_track(meid, None, len(tracks_map))
                )
                spans.append(
                    _span(
                        f"sp_m_{idx}_{meid}_{kind}",
                        arm,
                        meid,
                        kind,
                        mt_h,
                        mt_h + dur[kind],
                        f"{humanize_key(kind)} on {meid}",
                    )
                )

    _wire_causal_chains(marks)
    scored = run["status"] == "scored"
    series: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    rules: list[dict[str, Any]] = []
    truth = run["truth"] if isinstance(run["truth"], dict) else {}
    if scored:
        table, fault_spans, wafer_series = _scorecard(
            run["score"], truth, run["money_note"], arms_order, t0_h, horizon_h
        )
        tables.append(table)
        spans.extend(fault_spans)
        series.extend(wafer_series)
        for t in fault_spans:
            if t["track_id"]:
                tracks_map.setdefault(
                    t["track_id"],
                    _format_entity_track(t["track_id"], None, len(tracks_map)),
                )
        for k, mix_h in enumerate(truth.get("mix_switch_h") or []):
            if _num(mix_h) is not None and t0_h <= mix_h <= horizon_h:
                rules.append(
                    {
                        "id": f"mix_{k}",
                        "arm": "*",
                        "t_h": mix_h,
                        "label": "Mix switch",
                        "summary": "Customer mix switches: new products and suppliers.",
                    }
                )
    else:
        live_rows = []
        for arm_name in arms_order:
            am = [m for m in marks if m["arm"] == arm_name]
            cnt = Counter(m["category"] for m in am)
            found_n = sum(
                m["category"] == "verdict"
                and m["_raw_data"].get("verdict") == FAULT_FOUND
                for m in am
            )
            cells = _rec(
                "arm,day,wakes,claims,inspections,found,wrong,runtime",
                ARM_LABELS.get(arm_name, arm_name),
                f"{max((m['t_h'] for m in am), default=t0_h) / 24 + 1:.1f}",
                cnt["wake"],
                cnt["claim"],
                cnt["inspection"],
                found_n,
                cnt["verdict"] - found_n,
                cnt["error"] + cnt["budget"] + cnt["quota_pause"],
            )
            live_rows.append(
                _row(
                    f"live_{arm_name}",
                    "plain",
                    cells,
                    f"{cells['arm']}: so far",
                    dict(cnt),
                )
            )
        tables.append(
            _tbl(
                "scorecard_live",
                "timeline",
                "*",
                "So far (not scored)",
                "No score until the run ends; fault bands come with the score.",
                "arm:Arm:left|day:Day:right|wakes:Wakes:right|claims:Claims:right|"
                "inspections:Insp.:right|found:Found:right|wrong:Wrong insp.:right|"
                "runtime:Runtime alerts:right",
                live_rows,
            )
        )

    resumed_at = rmeta.get("resumed_at_h")
    if isinstance(resumed_at, dict):
        for arm_name, h in resumed_at.items():
            if _num(h) is not None:
                rules.append(
                    {
                        "id": f"resume_{arm_name}",
                        "arm": arm_name,
                        "t_h": h,
                        "label": "Resumed",
                        "summary": f"Job {rmeta.get('resumed_from')} stopped at its "
                        f"day save here; this job resumed it.",
                    }
                )

    checker = {
        k: _num(_setting(cfg, run["record"], "methods", f"checker.{k}"))
        for k in ("kappa", "window_h", "expire_h", "max_open_h", "start_alpha")
    }
    checker_cfg = checker if all(v for v in checker.values()) else None
    start_alpha = checker["start_alpha"]
    strips: list[dict[str, Any]] = []
    for arm_name in arms_order:
        am = [m for m in marks if m["arm"] == arm_name]
        thr_pts = []
        for m in am:
            av = (
                _num(m["_raw_data"].get("alpha_after"))
                if m["category"] == "threshold"
                else None
            )
            if av is not None and av > 0:
                thr_pts.append([m["t_h"], math.log10(1.0 / av)])
        if thr_pts:
            thrs = (
                [
                    {
                        "y": math.log10(1.0 / start_alpha),
                        "label": "start",
                        "tone": "plain",
                    }
                ]
                if start_alpha
                else []
            )
            series.append(
                _ser(
                    f"thr_{arm_name}",
                    arm_name,
                    "threshold",
                    "Acceptance bar, log10(1/α)",
                    "log10(1/α)",
                    f"{ARM_LABELS.get(arm_name, arm_name)} bar",
                    "step",
                    thr_pts[:: max(1, len(thr_pts) // 300)],
                    thrs,
                )
            )
        strips.extend(_strips(events, arm_name, t0_h, horizon_h))
        tables.extend(
            _build_arm_ledgers(
                arm_name, am, spans, tracks_map, checker_cfg, carried, run["samples"]
            )
        )
    for m in marks:
        m.pop("_raw_data", None)

    model_counts = run["model_claims"] or model_claim_counts(events)
    legend = _legend(spans, rules, series)
    status_note, chips = _header(run, rmeta, t0_h, horizon_h, model_counts, marks)
    meta = _rec(
        "run_id,label,title,subtitle_chips,t_start_h,horizon_h,arms,arm_labels,default_arm,"
        "scored,status,status_note,continued_from,code_version,code_versions,"
        "resumed_from,resumed_at_h,model_claims,tone_labels,provenance,extra",
        run_id,
        run_id,
        f"Run {run_id}",
        chips,
        t0_h,
        horizon_h,
        arms_order,
        {a: ARM_LABELS.get(a, a) for a in arms_order},
        default_arm,
        scored,
        run["status"],
        status_note,
        rmeta.get("continued_from"),
        rmeta.get("code_version"),
        rmeta.get("code_versions"),
        rmeta.get("resumed_from"),
        resumed_at,
        model_counts,
        TONE_LABELS,
        {"job_id": run_id, "code_version": rmeta.get("code_version")},
        {"arm_count": len(arms_order), "event_count": len(marks)},
    )
    samples = {
        e: {
            src: [[r.get("t_h"), r.get("values") or {}] for r in rows]
            for src, rows in by.items()
        }
        for e, by in (run["samples"] or {}).items()
    }
    raw_b = _rec(
        "schema,meta,lanes,tracks,spans,marks,series,tables,inputs,legend,rules,strips,samples",
        SCHEMA_VERSION,
        meta,
        LANES,
        list(tracks_map.values()),
        spans,
        marks,
        series,
        tables,
        _build_inputs(run["record"], cfg, meanings),
        legend,
        rules,
        strips,
        samples,
    )
    return normalize_bundle(scrub_paths(raw_b, roots))


def _legend(spans: list[dict], rules: list[dict], series: list[dict]) -> list[dict]:
    """Legend entries for the bands, lines and curves this run has."""
    present = {s["fields"]["kind"] for s in spans}
    out = [
        {"kind": "band", "tone": tone, "style": style, "label": label, "detail": detail}
        for key, (tone, style, label, detail) in BANDS.items()
        if key in present
    ]
    for label in dict.fromkeys(r["label"] for r in rules):
        detail = next(r["summary"] for r in rules if r["label"] == label)
        out.append({"kind": "rule", "label": label, "detail": detail})
    for s in series:
        if s["panel"] == "wafers":
            out.append(
                {
                    "kind": "series",
                    "dash": s["dash"],
                    "label": s["label"],
                    "detail": "Wafers counted by the scorer, cumulative",
                }
            )
    return out


def _header(
    run: dict,
    rmeta: dict,
    t0_h: float,
    horizon_h: float,
    model_counts: dict,
    marks: list[dict],
) -> tuple[str, list[dict[str, str]]]:
    """The run's status line and header chips (short text, detail on hover)."""
    d_start = int(t0_h // 24) + 1
    d_end = max(d_start, math.ceil(horizon_h / 24.0))
    chips = [
        {"text": f"Days {d_start}–{d_end}", "title": f"{t0_h:.0f}–{horizon_h:.0f} h"}
    ]
    if rmeta.get("seed") is not None:
        chips.append({"text": f"Seed {rmeta['seed']}", "title": "Fab seed"})
    if rmeta.get("scenario"):
        chips.append(
            {"text": humanize_key(str(rmeta["scenario"])), "title": "Scenario"}
        )
    if rmeta.get("continued_from"):
        chips.append(
            {
                "text": f"Continues {rmeta['continued_from']}",
                "title": "Same fab, carried on from this earlier run",
            }
        )
    versions = rmeta.get("code_versions")
    if rmeta.get("resumed_from"):
        ran = (
            "; ".join(f"job {j} ran code {c}" for j, c in versions.items())
            if isinstance(versions, dict)
            else ""
        )
        chips.append(
            {
                "text": f"Resumed from {rmeta['resumed_from']}",
                "title": f"Stopped at a day save and resumed. {ran}".strip(),
            }
        )
    if isinstance(versions, dict) and len(set(versions.values())) > 1:
        chips.append(
            {
                "text": f"Code {' → '.join(dict.fromkeys(versions.values()))}",
                "title": "; ".join(f"job {j}: {c}" for j, c in versions.items()),
            }
        )
    elif rmeta.get("code_version"):
        chips.append({"text": f"Code {rmeta['code_version']}", "title": "Code version"})
    chips.append(
        {
            "text": f"Model claims: {model_words(model_counts)}",
            "title": "Learned: "
            + (
                ", ".join(
                    f"{c} {n}" for c, n in model_counts.get("learned", {}).items()
                )
                or "none"
            )
            + f"; fits: {model_counts.get('fitted_on_gpu', 0)} on the GPU, "
            f"{model_counts.get('fitted_on_vm', 0)} on the VM",
        }
    )
    agents = [m for m in marks if m["arm"] == "agents"] or marks
    at_h = max((m["t_h"] for m in agents), default=t0_h)
    wall = max((m["wall"] for m in agents if m["wall"]), default=None)
    status = run["status"]
    if status == "running":
        note = f"Running: day {at_h / 24 + 1:.1f} of {d_end}" + (
            f", last event {wall[:16].replace('T', ' ')} UTC" if wall else ""
        )
        chips.append({"text": "Running", "title": note})
    elif status == "stopped":
        note = f"Stopped at its day save, day {at_h / 24 + 1:.1f}; resumes as a new job"
        chips.append({"text": "Stopped", "title": note})
    else:
        note = "Scored"
    return note, chips


def _load_meanings(path: Path | None) -> dict[str, Any]:
    if path is None:
        env = os.environ.get(MEANINGS_ENV)
        path = Path(env) if env else None
    return (
        json.loads(path.read_text(encoding="utf-8")) if path and path.is_file() else {}
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Build the page from job ids; print the new build folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    pick = parser.add_mutually_exclusive_group(required=True)
    pick.add_argument("--job", action="append", help="a job id (repeat, picker order)")
    pick.add_argument("--add", metavar="JOB_ID", help="the newest build plus this run")
    parser.add_argument(
        "--root", action="append", type=Path, default=[], help="run root"
    )
    parser.add_argument("--out", type=Path, required=True, help="parent of the builds")
    parser.add_argument("--label", action="append", default=[], metavar="RUN_ID=TEXT")
    parser.add_argument("--meanings", type=Path, help="viz_input_meanings.json")
    parser.add_argument("--inline", action="store_true", help="also one file (≤16 MB)")
    args = parser.parse_args(argv)
    env_roots = [Path(p) for p in os.environ.get(ROOTS_ENV, "").split(os.pathsep) if p]
    roots = args.root or env_roots
    if not roots:
        parser.error(f"give --root (or {ROOTS_ENV})")
    labels = dict(item.split("=", 1) for item in args.label)
    jobs = list(args.job or [])
    if args.add:
        prev = latest_build(args.out)
        manifest = (
            json.loads((prev / "manifest.json").read_text()) if prev else {"runs": []}
        )
        jobs = [r["run_id"] for r in manifest["runs"]]
        kept = {
            r["run_id"]: r["label"]
            for r in manifest["runs"]
            if r["label"] != r["run_id"]
        }
        labels = kept | labels
        done = {r["run_id"] for r in manifest["runs"] if r.get("status") == "scored"}
        if args.add in done:
            print(f"{args.add} is already on the newest page", file=sys.stderr)
            print(prev)
            return 0
        jobs += [] if args.add in jobs else [args.add]  # a live snapshot is rebuilt
    meanings = _load_meanings(args.meanings)
    guard = [str(r.resolve()) for r in roots] + [str(args.out.resolve())]
    guard += [str(args.meanings.resolve().parent)] if args.meanings else []
    bundles = [
        adapt_run(find_run(job, roots), meanings=meanings, roots=[*roots, *guard])
        for job in jobs
    ]
    written = build_viewer_bundle_set(
        bundles,
        args.out,
        labels=labels,
        write_inline=args.inline,
        input_sources=[f"runs/{job}" for job in jobs],
        command=scrub_paths(
            ["viz_explorer.py", *(argv or sys.argv[1:])], [*roots, *guard]
        ),
        guard_roots=guard,
    )
    print(written["folder"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
