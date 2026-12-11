"""Course virtual-metrology data (syllabus Module 7): the bulk of the etch stream.

1,200 etch wafers on chambers A and B in run order, 40 sensor summaries (the chosen
step's means become columns), CD-SEM on 465 wafers, 5 logged cleans and a gauge study.
The 14 aborted runs (``recipe_complete == 0``, none measured) are dropped, as the course
notebook does; they stretched every spread. ``y`` is each wafer's CD
as a fraction off the measured mean, ``extra["cd_mean_nm"]``. Unmeasured wafers get the
VM fill-in (ridge on the sensor means) plus a residual drawn from the measured wafers,
so every row carries ``y``. Gauge rows give the CD-SEM repeatability as ``y``.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from ai_semi.config import COURSE_DIR, keyed
from ai_semi.interfaces import Adapter
from ai_semi.types import Table


def _sensor_columns(dictionary: pd.DataFrame, step: str) -> tuple[dict[str, str], list]:
    """Feature code -> clean column name for ``step``'s means, and raw sensor names."""
    out, raw = {}, []
    for code, block, meaning in dictionary[["column", "block", "meaning"]].itertuples(
        index=False
    ):
        parts = meaning.split("|")
        if block == "sensor" and parts[1:] == [step, "mean"]:
            sensor = parts[0]
            raw.append(sensor)
            out[code] = re.sub(r"[^a-z0-9]+", "_", sensor.lower()).strip("_") + "_mean"
    return out, raw


def _trace_stats(
    traces: pd.DataFrame, wafer_ids: pd.Series, raw_sensors: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Mean 100-step profile (main-etch zeroed, float32) and within-step noise SD."""
    sub = traces[traces["wafer_id"].isin(wafer_ids)]
    arr = np.stack(
        [
            g.sort_values("t_s")[raw_sensors].to_numpy(float)
            for _, g in sub.groupby("wafer_id", sort=True)
        ]
    )
    prof = arr.mean(axis=0)
    profile = (prof - prof[20:75].mean(axis=0, keepdims=True)).astype(np.float32)
    resids = []
    for slc in (slice(0, 20), slice(20, 75), slice(75, 100)):
        step_prof = prof[slc] - prof[slc].mean(axis=0, keepdims=True)
        resids.append(
            arr[:, slc] - arr[:, slc].mean(axis=1, keepdims=True) - step_prof[None]
        )
    noise_sd = np.concatenate(resids, axis=1).std(axis=(0, 1)).astype(np.float32)
    return profile, noise_sd


class CourseVmAdapter(Adapter):
    """Course VM wafers as etch rows (``kind="etch"``) and gauge rows."""

    name = "course_vm"

    def load(self, cfg: dict[str, Any]) -> Table:
        folder = COURSE_DIR / cfg["dir"]
        features = pd.read_csv(folder / "vm_features.csv")
        features = features[features["recipe_complete"] == 1]  # aborted runs out
        labels = pd.read_csv(folder / "vm_labels.csv")
        columns, raw_sensors = _sensor_columns(
            pd.read_csv(folder / "vm_feature_dictionary.csv"), cfg["step"]
        )
        traces = pd.read_csv(folder / "vm_traces_subset.csv")
        trace_profile, trace_noise_sd = _trace_stats(
            traces, features["wafer_id"], raw_sensors
        )
        etch = features.rename(columns=columns)[
            [
                "wafer_id",
                "chamber",
                "run_index",
                "wafers_since_clean",
                *columns.values(),
            ]
        ]
        cd = labels.groupby("wafer_id")["cd_measured_nm"].mean()
        etch = etch.merge(
            cd.rename("cd_nm"), left_on="wafer_id", right_index=True, how="left"
        )
        sensors = list(columns.values())
        x = etch[sensors].to_numpy(float)
        x = (x - x.mean(0)) / (x.std(0) + 1e-12)
        cd_mean_nm = float(np.nanmean(etch["cd_nm"]))
        y = etch["cd_nm"].to_numpy(float) / cd_mean_nm - 1.0
        known = np.isfinite(y)
        design = np.c_[np.ones(len(x)), x]
        lhs = design[known].T @ design[known] + cfg["ridge"] * np.eye(design.shape[1])
        coef = np.linalg.solve(lhs, design[known].T @ y[known])
        resid = y[known] - design[known] @ coef
        fill = design @ coef + keyed(0, "vm_fill").choice(resid, size=len(y))
        etch["y"] = np.where(known, y, fill)
        etch["measured"] = known
        frame = etch.assign(
            dataset="course_vm", kind="etch", group=etch["chamber"], label=np.nan
        ).rename(columns={"run_index": "order"})
        study = pd.read_csv(folder / "vm_gauge_study.csv")
        mean = study.groupby("study_wafer")["cd_measured_nm"].transform("mean")
        gauge = pd.DataFrame(
            {
                "dataset": "course_vm",
                "kind": "gauge",
                "group": study["study_wafer"],
                "order": study["repeat"],
                "label": np.nan,
                "y": study["cd_measured_nm"] / mean - 1.0,
            }
        )
        out = pd.concat([frame, gauge], ignore_index=True)
        provenance = {
            "source": "course site clone, Module 7 Virtual Metrology",
            "license": "course material, coursework use only",
            "measured_wafers": int(known.sum()),
            "vm_fill_resid_sd": float(resid.std()),
        }
        extra = {
            "sensors": sensors,
            "cd_mean_nm": cd_mean_nm,
            "trace_profile": trace_profile,
            "trace_noise_sd": trace_noise_sd,
        }
        return Table("course_vm", out, provenance, extra)
