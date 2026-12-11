"""Domain-agnostic schema normalization for ``viz_bundle/1`` telemetry bundles.

Implements a tolerant reader (Postel's Law): sanitizes non-finite floats recursively,
auto-discovers unlisted arms, lanes, and entity tracks, normalizes visual tones and
shapes to bounded vocabularies, and guarantees strict RFC 8259 JSON serialization.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

SCHEMA_VERSION = "viz_bundle/1"
SPAN_TONES: frozenset[str] = frozenset({"fault", "watch", "warn", "good", "neutral"})
SPAN_STYLES: frozenset[str] = frozenset(
    {"solid", "hatched", "outline", "dotted", "band", "dark"}
)
MARK_SHAPES: frozenset[str] = frozenset(
    {"pill", "chip", "chevron", "diamond", "triangle", "tick"}
)
MARK_TONES: frozenset[str] = frozenset(
    {"fault", "good", "strong", "weak", "info", "warn", "wrong", "plain", "muted"}
)
SERIES_STYLES: frozenset[str] = frozenset({"line", "step", "area", "points"})
SERIES_DASHES: frozenset[str] = frozenset({"solid", "dashed", "dotted"})
STATUSES: frozenset[str] = frozenset({"scored", "running", "stopped", "unscored"})
_KEY_SPLIT_RE = re.compile(r"[._:/-]+")


def humanize_key(key: str) -> str:
    """Convert an identifier or dotted config key into plain words (unitless).

    Args:
        key: Raw identifier string (e.g., ``"bocpd.hazard_rate_h"``).

    Returns:
        Human-readable label with sentence capitalization.
    """
    cleaned = " ".join(part for part in _KEY_SPLIT_RE.split(str(key).strip()) if part)
    return (cleaned[0].upper() + cleaned[1:]) if cleaned else "Unnamed item"


def sanitize_fields(value: Any) -> Any:
    """Sanitize detail fields while preserving non-finite floats as string tags.

    Args:
        value: Arbitrary nested mapping, sequence, or scalar from untrusted logs.

    Returns:
        RFC 8259-safe structure where non-finite floats become ``"NaN"``/``"±Inf"``.
    """
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return "NaN" if math.isnan(value) else ("+Inf" if value > 0 else "-Inf")
    if isinstance(value, dict):
        return {str(k): sanitize_fields(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [sanitize_fields(item) for item in value]
    return value if isinstance(value, str | int | bool) or value is None else str(value)


def sanitize_json(value: Any) -> Any:
    """Recursively replace any remaining non-finite floats with ``None``.

    Args:
        value: Arbitrary nested Python object prior to JSON serialization.

    Returns:
        JSON-serializable structure with zero ``NaN`` or ``Infinity`` floats.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [sanitize_json(item) for item in value]
    return value if isinstance(value, str | int | bool) or value is None else str(value)


def _num(value: Any, fallback: float | None = 0.0) -> float | None:
    if isinstance(value, bool) or value is None:
        return fallback
    try:
        v = float(value)
    except (TypeError, ValueError):
        return fallback
    return v if math.isfinite(v) else fallback


def _enum_or(val: Any, allowed: frozenset[str], default: str) -> str:
    s = str(val or default)
    return s if s in allowed else default


def _rec(keys: str, *vals: Any) -> dict[str, Any]:
    return dict(zip(keys.split(","), vals, strict=True))


def _normalize_points(raw_points: Any) -> list[list[float]]:
    if not isinstance(raw_points, list | tuple):
        return []
    pts: list[list[float]] = []
    for pair in raw_points:
        if isinstance(pair, list | tuple) and len(pair) >= 2:
            xv, yv = _num(pair[0], None), _num(pair[1], None)
            if xv is not None and yv is not None:
                pts.append([round(xv, 6), round(yv, 6)])
    return pts


def _normalize_mini_series(raw_ms: Any) -> dict[str, Any] | None:
    if not isinstance(raw_ms, dict):
        return None
    pts = _normalize_points(raw_ms.get("points"))
    if not pts:
        return None
    thr = _num(raw_ms.get("threshold"), None)
    return _rec(
        "label,unit,threshold,threshold_label,points",
        str(raw_ms.get("label") or "Trajectory"),
        str(raw_ms.get("unit") or ""),
        round(thr, 6) if thr is not None else None,
        str(raw_ms.get("threshold_label") or "Threshold"),
        pts,
    )


def _normalize_chart_ref(raw: Any) -> dict[str, Any] | None:
    """A chart drawn from the bundle's samples: one value key on one track."""
    if not isinstance(raw, dict) or not raw.get("track_id") or not raw.get("key"):
        return None
    marker = _num(raw.get("marker_t_h"), None)
    return _rec(
        "track_id,key,title,marker_t_h,marker_label",
        str(raw["track_id"]),
        str(raw["key"]),
        str(raw.get("title") or humanize_key(str(raw["key"]))),
        round(marker, 6) if marker is not None else None,
        str(raw.get("marker_label") or ""),
    )


def _normalize_chip(raw: Any) -> dict[str, str] | None:
    """A header chip: short text, with detail on hover."""
    if isinstance(raw, dict) and raw.get("text"):
        return {"text": str(raw["text"]), "title": str(raw.get("title") or "")}
    return {"text": str(raw), "title": ""} if raw is not None and str(raw) else None


def _normalize_samples(raw: Any) -> dict[str, dict[str, list[list[Any]]]]:
    """``{track: {source: [[t_h, {key: value}], ...]}}``, time-ordered."""
    out: dict[str, dict[str, list[list[Any]]]] = {}
    for tid, by_src in (raw or {}).items() if isinstance(raw, dict) else ():
        if not isinstance(by_src, dict):
            continue
        for src, rows in by_src.items():
            pts = []
            for row in rows if isinstance(rows, list) else ():
                pair = row if isinstance(row, list | tuple) else None
                t_h = _num(pair[0] if pair else (row or {}).get("t_h"), None)
                vals = pair[1] if pair and len(pair) > 1 else (row or {}).get("values")
                if t_h is not None and isinstance(vals, dict):
                    pts.append([round(t_h, 6), sanitize_json(vals)])
            if pts:
                pts.sort(key=lambda p: p[0])
                out.setdefault(str(tid), {})[str(src)] = pts
    return out


def normalize_bundle(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a raw telemetry dictionary into ``viz_bundle/1``.

    Args:
        raw: Unvalidated bundle dictionary with times in hours (``*_h``).

    Returns:
        Normalized ``viz_bundle/1`` dictionary safe for ``to_strict_json``.

    Raises:
        TypeError: If ``raw`` is not a dictionary.
    """
    if not isinstance(raw, dict):
        raise TypeError(f"Expected bundle dict, got {type(raw).__name__}")

    rmeta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
    run_id = str(rmeta.get("run_id") or raw.get("run_id") or "unknown_run")
    arms: list[str] = []

    def reg_arm(val: Any) -> str:
        name = str(val or "").strip()
        if not name or name == "*":
            return "*"
        if name not in arms:
            arms.append(name)
        return name

    for item in rmeta.get("arms") or []:
        if item and str(item).strip() != "*":
            reg_arm(item)

    lanes_map: dict[str, dict[str, Any]] = {}
    for i, ln in enumerate(raw.get("lanes") or []):
        if isinstance(ln, dict) and ln.get("id"):
            lid = str(ln["id"])
            lbl = str(ln.get("label") or humanize_key(lid))
            ord_v = int(_num(ln.get("order"), (i + 1) * 10) or 0)
            lanes_map[lid] = _rec(
                "id,label,question,order",
                lid,
                lbl,
                str(ln.get("question") or f"{lbl}?"),
                ord_v,
            )

    def ensure_lane(val: Any) -> str:
        lid = str(val or "activity").strip() or "activity"
        if lid not in lanes_map:
            lbl = humanize_key(lid)
            lanes_map[lid] = _rec(
                "id,label,question,order",
                lid,
                lbl,
                f"{lbl}?",
                100 + len(lanes_map) * 10,
            )
        return lid

    tracks_map: dict[str, dict[str, Any]] = {}
    for i, tr in enumerate(raw.get("tracks") or []):
        if isinstance(tr, dict) and tr.get("id"):
            tid, gid = str(tr["id"]), str(tr.get("group_id") or "entities")
            tracks_map[tid] = _rec(
                "id,label,group_id,group_label,order",
                tid,
                str(tr.get("label") or tid),
                gid,
                str(tr.get("group_label") or humanize_key(gid)),
                int(_num(tr.get("order"), i) or i),
            )

    def ensure_track(val: Any) -> str | None:
        tid = str(val or "").strip()
        if not tid or tid == "line":
            return None
        if tid not in tracks_map:
            tracks_map[tid] = _rec(
                "id,label,group_id,group_label,order",
                tid,
                tid,
                "discovered",
                "Discovered entities",
                1000 + len(tracks_map),
            )
        return tid

    samples = _normalize_samples(raw.get("samples"))

    bounds: list[float] = []
    spans: list[dict[str, Any]] = []
    for i, sp in enumerate(raw.get("spans") or []):
        if not isinstance(sp, dict):
            continue
        sh, eh = _num(sp.get("start_h"), None), _num(sp.get("end_h"), None)
        eh = sh if eh is None else eh
        if sh is None or eh is None:
            continue
        sh, eh = min(sh, eh), max(sh, eh)
        bounds.extend((sh, eh))
        spans.append(
            _rec(
                "id,arm,track_id,lane,start_h,end_h,label,tone,style,summary,fields",
                str(sp.get("id") or f"span_{i}"),
                reg_arm(sp.get("arm")),
                ensure_track(sp.get("track_id")),
                ensure_lane(sp.get("lane") or "outcomes"),
                round(sh, 6),
                round(eh, 6),
                str(sp.get("label") or "Interval"),
                _enum_or(sp.get("tone"), SPAN_TONES, "neutral"),
                _enum_or(sp.get("style"), SPAN_STYLES, "solid"),
                str(sp.get("summary") or ""),
                sanitize_fields(sp.get("fields") or {}),
            )
        )

    marks: list[dict[str, Any]] = []
    mk_keys = (
        "id,arm,t_h,wall,track_id,lane,actor,category,tone,shape,label,"
        "summary,parent_id,routine,fields,code,mini_series,chart_ref"
    )
    for i, mk in enumerate(raw.get("marks") or []):
        if not isinstance(mk, dict):
            continue
        th = _num(mk.get("t_h"), None)
        if th is None:
            continue
        bounds.append(th)
        mid = str(mk.get("id") or f"mark_{i}")
        praw = str(mk.get("parent_id") or "").strip()
        marks.append(
            _rec(
                mk_keys,
                mid,
                reg_arm(mk.get("arm")),
                round(th, 6),
                str(mk["wall"]) if mk.get("wall") else None,
                ensure_track(mk.get("track_id")),
                ensure_lane(mk.get("lane") or "activity"),
                str(mk.get("actor") or "system"),
                str(mk.get("category") or "event"),
                _enum_or(mk.get("tone"), MARK_TONES, "plain"),
                _enum_or(mk.get("shape"), MARK_SHAPES, "chip"),
                str(mk.get("label") or humanize_key(mk.get("category"))),
                str(mk.get("summary") or ""),
                praw if praw and praw != mid else None,
                bool(mk.get("routine", False)),
                sanitize_fields(mk.get("fields") or {}),
                str(mk["code"]) if mk.get("code") else None,
                _normalize_mini_series(mk.get("mini_series")),
                _normalize_chart_ref(mk.get("chart_ref")),
            )
        )

    series_list: list[dict[str, Any]] = []
    s_keys = (
        "id,arm,panel,panel_title,unit,label,tone,style,dash,scale,points,thresholds"
    )
    for i, ser in enumerate(raw.get("series") or []):
        if not isinstance(ser, dict):
            continue
        pts = _normalize_points(ser.get("points"))
        bounds.extend(pt[0] for pt in pts)
        thrs = [
            _rec(
                "y,label,tone",
                round(float(_num(t["y"])), 6),
                str(t.get("label") or ""),
                _enum_or(t.get("tone"), MARK_TONES, "plain"),
            )
            for t in (ser.get("thresholds") or [])
            if isinstance(t, dict) and _num(t.get("y"), None) is not None
        ]
        series_list.append(
            _rec(
                s_keys,
                str(ser.get("id") or f"series_{i}"),
                reg_arm(ser.get("arm")),
                str(ser.get("panel") or "default"),
                str(ser.get("panel_title") or "Time series"),
                str(ser.get("unit") or ""),
                str(ser.get("label") or f"Series {i + 1}"),
                _enum_or(ser.get("tone"), MARK_TONES, "plain"),
                _enum_or(ser.get("style"), SERIES_STYLES, "line"),
                _enum_or(ser.get("dash"), SERIES_DASHES, "solid"),
                "log" if ser.get("scale") == "log" else "linear",
                pts,
                thrs,
            )
        )

    tables: list[dict[str, Any]] = []
    r_keys = (
        "id,cells,tone,summary,fields,code,mini_series,chart_ref,jump_t_h,jump_track_id"
    )
    for i, tbl in enumerate(raw.get("tables") or []):
        if not isinstance(tbl, dict):
            continue
        cols = [
            _rec(
                "key,label,align",
                str(c.get("key") or f"c_{j}"),
                str(c.get("label") or humanize_key(c.get("key") or f"c_{j}")),
                str(c.get("align") or "left"),
            )
            for j, c in enumerate(tbl.get("columns") or [])
            if isinstance(c, dict)
        ]
        rows = []
        for r_i, row in enumerate(tbl.get("rows") or []):
            if not isinstance(row, dict):
                continue
            jt = _num(row.get("jump_t_h"), None)
            rows.append(
                _rec(
                    r_keys,
                    str(row.get("id") or f"row_{r_i}"),
                    sanitize_fields(row.get("cells") or {}),
                    _enum_or(row.get("tone"), MARK_TONES, "plain"),
                    str(row.get("summary") or ""),
                    sanitize_fields(row.get("fields") or {}),
                    str(row["code"]) if row.get("code") else None,
                    _normalize_mini_series(row.get("mini_series")),
                    _normalize_chart_ref(row.get("chart_ref")),
                    round(jt, 6) if jt is not None else None,
                    ensure_track(row.get("jump_track_id")),
                )
            )
        tables.append(
            _rec(
                "id,tab,arm,title,subtitle,empty_message,columns,rows",
                str(tbl.get("id") or f"table_{i}"),
                str(tbl.get("tab") or "ledger"),
                reg_arm(tbl.get("arm")),
                str(tbl.get("title") or "Table"),
                str(tbl.get("subtitle") or ""),
                str(tbl.get("empty_message") or "No rows recorded."),
                cols,
                rows,
            )
        )

    inputs: list[dict[str, Any]] = []
    for i, grp in enumerate(raw.get("inputs") or []):
        if not isinstance(grp, dict):
            continue
        flds = [
            _rec(
                "key,label,value,default,unit,changed,description",
                str(f["key"]),
                str(f.get("label") or f["key"]),
                sanitize_json(f.get("value")),
                sanitize_json(f.get("default")),
                str(f["unit"]) if f.get("unit") else None,
                bool(f.get("changed", False)),
                str(f.get("description") or "").strip() or humanize_key(str(f["key"])),
            )
            for f in (grp.get("fields") or [])
            if isinstance(f, dict) and f.get("key")
        ]
        g_title = str(grp.get("title") or humanize_key(grp.get("id") or "inputs"))
        inputs.append(
            _rec(
                "id,title,note,fields",
                str(grp.get("id") or f"group_{i}"),
                g_title,
                str(grp.get("note") or ""),
                flds,
            )
        )

    legend = [
        _rec(
            "kind,tone,style,dash,label,detail",
            _enum_or(item.get("kind"), frozenset({"band", "rule", "series"}), "band"),
            _enum_or(item.get("tone"), SPAN_TONES | MARK_TONES, "neutral"),
            _enum_or(item.get("style"), SPAN_STYLES, "solid"),
            _enum_or(item.get("dash"), SERIES_DASHES, "solid"),
            str(item.get("label") or "Item"),
            str(item.get("detail") or ""),
        )
        for item in raw.get("legend") or []
        if isinstance(item, dict)
    ]
    rules = []
    for i, ru in enumerate(raw.get("rules") or []):
        th = _num(ru.get("t_h"), None) if isinstance(ru, dict) else None
        if th is not None:
            rules.append(
                _rec(
                    "id,arm,t_h,label,summary",
                    str(ru.get("id") or f"rule_{i}"),
                    reg_arm(ru.get("arm")),
                    round(th, 6),
                    str(ru.get("label") or "Event"),
                    str(ru.get("summary") or ""),
                )
            )
    strips = []
    for i, st in enumerate(raw.get("strips") or []):
        if not isinstance(st, dict):
            continue
        bin_h, start = _num(st.get("bin_h"), 1.0) or 1.0, _num(st.get("t0_h"), 0.0)
        counts = [max(0.0, _num(c, 0.0) or 0.0) for c in st.get("counts") or []]
        strips.append(
            _rec(
                "id,arm,label,unit,bin_h,t0_h,counts,total",
                str(st.get("id") or f"strip_{i}"),
                reg_arm(st.get("arm")),
                str(st.get("label") or humanize_key(str(st.get("id") or "rows"))),
                str(st.get("unit") or "rows"),
                max(bin_h, 1e-3),
                start,
                counts,
                sum(counts),
            )
        )

    arms = arms or ["default"]
    def_arm = str(rmeta.get("default_arm") or "")
    def_arm = def_arm if def_arm in arms else arms[-1]
    t0_in, t1_in = (
        _num(rmeta.get("t_start_h"), None),
        _num(rmeta.get("horizon_h"), None),
    )
    t0 = (
        min([t0_in, *bounds])
        if t0_in is not None and bounds
        else (t0_in if t0_in is not None else (min(bounds) if bounds else 0.0))
    )
    t1 = (
        max([t1_in, *bounds])
        if t1_in is not None and bounds
        else (t1_in if t1_in is not None else (max(bounds) if bounds else t0 + 24.0))
    )
    t1 = t0 + 1.0 if t1 <= t0 else t1

    chips = [c for c in map(_normalize_chip, rmeta.get("subtitle_chips") or []) if c]
    status = _enum_or(
        rmeta.get("status"),
        STATUSES,
        "scored" if rmeta.get("scored") else "unscored",
    )
    versions = rmeta.get("code_versions")
    raw_at = rmeta.get("resumed_at_h")
    raw_at = raw_at if isinstance(raw_at, dict) else {"*": raw_at}
    resumed_at = {
        str(k): round(h, 6)
        for k, v in raw_at.items()
        if (h := _num(v, None)) is not None
    }
    raw_labels = rmeta.get("arm_labels")
    raw_labels = raw_labels if isinstance(raw_labels, dict) else {}
    arm_labels = {a: str(raw_labels.get(a) or humanize_key(a)) for a in arms}
    cont = str(rmeta["continued_from"]) if rmeta.get("continued_from") else None
    cver = str(rmeta["code_version"]) if rmeta.get("code_version") else None
    meta = _rec(
        "run_id,label,title,subtitle_chips,t_start_h,horizon_h,arms,arm_labels,"
        "default_arm,scored,status,status_note,continued_from,code_version,code_versions,"
        "resumed_from,resumed_at_h,model_claims,tone_labels,provenance,extra",
        run_id,
        str(rmeta.get("label") or run_id),
        str(rmeta.get("title") or rmeta.get("label") or run_id),
        chips,
        round(t0, 6),
        round(t1, 6),
        arms,
        arm_labels,
        def_arm,
        bool(rmeta.get("scored", False)),
        status,
        str(rmeta.get("status_note") or ""),
        cont,
        cver,
        {str(k): str(v) for k, v in versions.items()}
        if isinstance(versions, dict)
        else None,
        str(rmeta["resumed_from"]) if rmeta.get("resumed_from") else None,
        resumed_at or None,
        sanitize_fields(rmeta["model_claims"])
        if isinstance(rmeta.get("model_claims"), dict)
        else None,
        {str(k): str(v) for k, v in (rmeta.get("tone_labels") or {}).items()},
        sanitize_fields(rmeta.get("provenance") or {}),
        sanitize_fields(rmeta.get("extra") or {}),
    )
    return sanitize_json(
        _rec(
            "schema,meta,lanes,tracks,spans,marks,series,tables,inputs,legend,rules,"
            "strips,samples",
            SCHEMA_VERSION,
            meta,
            sorted(lanes_map.values(), key=lambda x: (x["order"], x["id"])),
            sorted(tracks_map.values(), key=lambda x: (x["order"], x["id"])),
            spans,
            marks,
            series_list,
            tables,
            inputs,
            legend,
            rules,
            strips,
            samples,
        )
    )


def to_strict_json(bundle: dict[str, Any], indent: int | None = None) -> str:
    """Serialize a bundle dictionary to strict RFC 8259 JSON (``allow_nan=False``).

    Args:
        bundle: Normalized ``viz_bundle/1`` dictionary.
        indent: Optional indentation spaces; ``None`` writes compact JSON.

    Returns:
        UTF-8 JSON string guaranteed free of ``NaN`` and ``Infinity``.
    """
    seps = (",", ":") if indent is None else (",", ": ")
    return json.dumps(bundle, indent=indent, separators=seps, allow_nan=False)
