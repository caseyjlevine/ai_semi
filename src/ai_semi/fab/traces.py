"""Sealed 100-step 1 Hz within-wafer sensor traces and Module 7 step summaries.

Never imported by method or agent code (required test d). Each etched wafer's trace is
the course's 60-wafer step profile plus active process perturbations' main-etch shapes
plus fresh within-step noise, shifted per sensor so its main-etch mean equals the
wafer's reported ``sensor`` value. All RNG draws use dedicated ``trace_*`` keys so all
existing ``SOURCES`` remain float-for-float identical whether traces are on or off.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ai_semi.config import keyed

TRACE_LEN = 100
MAIN_ETCH = slice(20, 75)  # 55 steps, 1 Hz
OVERETCH = slice(75, 100)  # 25 steps, 1 Hz
STEPS = (("main_etch", MAIN_ETCH), ("overetch", OVERETCH))
FORMS = ("noise_burst", "overshoot", "spike", "plateau_droop", "slow_ramp")
TRACE_BYTES = TRACE_LEN * 5 * 4  # 2,000 bytes per wafer (float32)


def _norm_main(curve: np.ndarray) -> np.ndarray:
    """Zero outside ``MAIN_ETCH``, zero-mean and unit-peak on ``MAIN_ETCH``."""
    centered = curve.astype(np.float64) - float(curve.mean())
    centered /= float(np.max(np.abs(centered)))
    out = np.zeros(TRACE_LEN, dtype=np.float64)
    out[MAIN_ETCH] = centered
    return out


def _build_basis() -> dict[str, np.ndarray]:
    """The course HW1 forms fixed in time on the 55-step main-etch plateau (the burst
    and the spike are drawn per wafer by :func:`form_curve`)."""
    n = MAIN_ETCH.stop - MAIN_ETCH.start
    idx = np.arange(n, dtype=np.float64)
    u = np.linspace(0.0, 1.0, n)
    overshoot = np.exp(-idx / 6.0) * np.cos(idx * np.pi / 6.0)
    return {
        "overshoot": _norm_main(overshoot),
        "plateau_droop": _norm_main(-(u**3)),
        "slow_ramp": _norm_main(u),
    }


BASIS = _build_basis()
_BURST_WINDOW = np.sin(np.linspace(0.0, np.pi, 19))  # main-etch steps 18-36


def form_curve(form: str, rng: np.random.Generator) -> np.ndarray:
    """One wafer's unit shape for ``form``: zero outside the main etch, zero-mean and
    unit-peak on it.

    Args:
        form: One of :data:`FORMS`.
        rng: The wafer's own trace generator; draws the burst's signs and the spike's
            second (a real burst or spike has random signs and timing).

    Returns:
        A ``(100,)`` curve, unitless (scaled by the event's level move).
    """
    if form in BASIS:
        return BASIS[form]
    n = MAIN_ETCH.stop - MAIN_ETCH.start
    curve = np.zeros(n, dtype=np.float64)
    if form == "noise_burst":
        curve[18:37] = _BURST_WINDOW * rng.choice((-1.0, 1.0), size=19)
    elif form == "spike":
        at = int(rng.integers(1, n - 1))
        curve[at - 1 : at + 2] = (0.25, 1.0, 0.25)
    else:
        raise ValueError(f"trace form {form!r} not in {FORMS}")
    return _norm_main(curve)


_SLOPE_VECS = {
    name: (
        (
            t := np.arange(slc.stop - slc.start, dtype=np.float64)
            - (slc.stop - slc.start - 1) / 2.0
        ),
        float(t @ t),
    )
    for name, slc in STEPS
}


def pert_shape(seed: int, pert: Any, sensors: list[str]) -> tuple[int, str] | None:
    """Deterministic (sensor_idx, form) for an etch process change, or None.

    Recalibrations move the reading only (no shape), and non-sensor perturbations add
    nothing. Drift (``start_h == 0``) is keyed by the run's root seed so each chamber's
    drift sensor and form stay fixed across the whole run and any continuations.
    """
    if pert.step != "etch" or pert.shape == "fade" or pert.kind == "recalibration":
        return None
    moved = [i for i, s in enumerate(sensors) if pert.columns.get(s, 0.0) != 0.0]
    if not moved:
        return None
    rng = keyed(
        seed,
        "trace_pert",
        pert.kind,
        pert.machine or "",
        pert.product or "",
        round(float(pert.start_h), 6),
    )
    sensor_idx = moved[int(rng.integers(len(moved)))]
    form = FORMS[int(rng.integers(len(FORMS)))]
    return sensor_idx, form


def shape_delta(
    perts: list[Any],
    sensors: list[str],
    unit: dict[str, float],
    ctx: tuple[str, float, str, str, int],
    shape_k: float,
    seed_for: Any,
    rng: np.random.Generator,
) -> np.ndarray:
    """Combined ``(100, 5)`` shape offset for active etch perturbations on one wafer
    (``rng``: the wafer's trace generator, for :func:`form_curve`)."""
    delta = np.zeros((TRACE_LEN, len(sensors)), dtype=np.float64)
    if shape_k == 0.0:
        return delta
    step, t_h, machine, product, wsc = ctx
    for pert in perts:
        if not pert.on(step, t_h, machine, product):
            continue
        share = pert.share(t_h, wsc)
        if share <= 0.0:
            continue
        picked = pert_shape(seed_for(pert), pert, sensors)
        if picked is None:
            continue
        s_idx, form = picked
        sname = sensors[s_idx]
        level_move = pert.columns[sname] * share * unit[sname]
        delta[:, s_idx] += (shape_k * level_move) * form_curve(form, rng)
    return delta


def summarize_trace(trace: np.ndarray, sensors: list[str]) -> dict[str, float]:
    """Compute the 40 Module 7 summary features (5 sensors x 2 steps x 4 stats)."""
    arr = trace.astype(np.float64)
    bases = [s.removesuffix("_mean") for s in sensors]
    out: dict[str, float] = {}
    for step_name, slc in STEPS:
        seg = arr[slc]
        t_vec, denom = _SLOPE_VECS[step_name]
        means = seg.mean(axis=0)
        stds = seg.std(axis=0, ddof=1)
        slopes = (t_vec @ seg) / denom
        ranges = seg.max(axis=0) - seg.min(axis=0)
        for j, base in enumerate(bases):
            out[f"{base}_{step_name}_mean"] = round(float(means[j]), 6)
            out[f"{base}_{step_name}_std"] = round(float(stds[j]), 6)
            out[f"{base}_{step_name}_slope"] = round(float(slopes[j]), 6)
            out[f"{base}_{step_name}_range"] = round(float(ranges[j]), 6)
    return out


def make_wafer_trace(
    pools: Any,
    seed: int,
    uid: str,
    reported: dict[str, float],
    perts: list[Any],
    ctx: tuple[str, float, str, str, int],
    shape_k: float,
    seed_for: Any,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build one wafer's ``(100, 5)`` float32 trace and its 40 summary features."""
    sensors = pools.sensors
    n_s = len(sensors)
    profile = (
        pools.trace_profile.astype(np.float64)
        if pools.trace_profile is not None
        else np.zeros((TRACE_LEN, n_s), dtype=np.float64)
    )
    noise_sd = (
        pools.trace_noise_sd.astype(np.float64)
        if pools.trace_noise_sd is not None
        else np.ones(n_s, dtype=np.float64) * 0.1
    )
    rng = keyed(seed, "trace_wafer", uid)
    noise = rng.normal(0.0, noise_sd, size=(TRACE_LEN, n_s))
    # Shape draws come after the noise, so the noise stays as it was.
    delta = shape_delta(perts, sensors, pools.unit, ctx, shape_k, seed_for, rng)
    raw = profile + delta + noise
    rep = np.array([reported[s] for s in sensors], dtype=np.float64)
    raw += rep[None, :] - raw[MAIN_ETCH].mean(axis=0, keepdims=True)
    trace = raw.astype(np.float32)
    trace += rep.astype(np.float32)[None, :] - trace[MAIN_ETCH].mean(
        axis=0, keepdims=True
    )
    return trace, summarize_trace(trace, sensors)


def flush_traces(
    trace_dir: str, items: list[tuple[dict[str, Any], np.ndarray]]
) -> None:
    """Append released wafer traces to ``traces.f32`` and ``index.jsonl``."""
    if not items:
        return
    folder = Path(trace_dir)
    folder.mkdir(parents=True, exist_ok=True)
    raw_bytes = b"".join(
        np.ascontiguousarray(t, dtype=np.float32).tobytes() for _, t in items
    )
    idx_bytes = "".join(json.dumps(meta) + "\n" for meta, _ in items).encode()
    for name, payload in (("traces.f32", raw_bytes), ("index.jsonl", idx_bytes)):
        fd = os.open(folder / name, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            view = memoryview(payload)
            while view:
                view = view[os.write(fd, view) :]
        finally:
            os.close(fd)
