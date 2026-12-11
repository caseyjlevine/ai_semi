"""Released rows as tables, with a no-look-ahead view and drift-compensated depth."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ai_semi.traces import clean_trace_stats, trace_index
from ai_semi.types import SOURCES, Row

MIN_FIT_POINTS = 10
# Metrology kinds joined to the machine that made the wafer: kind -> (source, column).
JOINED = {"film": ("dep", "tool_id"), "adi_cd": ("litho", "scanner_id")}


class ReleasedTables:
    """Rows a method has seen, as one DataFrame per source.

    Args:
        as_of_h: Upper bound on ``known_at_h`` (a view never shows later rows).
    """

    def __init__(self, as_of_h: float = math.inf) -> None:
        self.rows: dict[str, list[dict]] = {s: [] for s in SOURCES}
        self.as_of_h = as_of_h
        self._frames: dict[str, tuple[int, pd.DataFrame]] = {}
        self._depth = pd.DataFrame()  # joined depth readings so far
        self._depth_seen = 0  # metrology rows already joined
        self._by_product: dict[str, list[float]] = {}
        self._fits: tuple[float, dict] = (-math.inf, {})

    def add(self, rows: list[Row]) -> None:
        """Take newly released rows."""
        for row in rows:
            if row.known_at_h > self.as_of_h:
                raise ValueError(
                    f"row known at {row.known_at_h} h; view ends {self.as_of_h} h"
                )
            self.rows.setdefault(row.source, []).append(
                row.values | {"known_at_h": row.known_at_h}
            )

    def table(self, source: str) -> pd.DataFrame:
        """One source's rows (empty frame if none)."""
        rows = self.rows.get(source, [])
        count, frame = self._frames.get(source, (0, pd.DataFrame()))
        if count < len(rows):  # extend the cached frame with the new rows only
            new = pd.DataFrame(rows[count:])
            frame = pd.concat([frame, new], ignore_index=True) if count else new
            self._frames[source] = (len(rows), frame)
        return frame

    def cut(self, as_of_h: float) -> ReleasedTables:
        """A view of the rows known by ``as_of_h`` (bounds only shrink)."""
        view = ReleasedTables(min(as_of_h, self.as_of_h))
        for source, rows in self.rows.items():
            view.rows[source] = [r for r in rows if r["known_at_h"] <= view.as_of_h]
        return view

    def now_h(self) -> float:
        """Latest ``known_at_h`` seen (0 if none)."""
        times = [rows[-1]["known_at_h"] for rows in self.rows.values() if rows]
        return max(times, default=0.0)

    def view(self, name: str) -> pd.DataFrame:
        """A table a screen or check reads: a source, ``depth``, ``trace_stats``
        (wet-clean cycle removed), ``trace`` (index), or a :data:`JOINED` kind."""
        if name == "depth":
            return self.depth()
        if name == "trace_stats":
            return clean_trace_stats(self)
        if name == "trace":
            return trace_index(self)
        if name not in JOINED:
            return self.table(name)
        source, column = JOINED[name]
        met, made = self.table("metrology"), self.table(source)
        if met.empty or made.empty:
            return pd.DataFrame()
        reads = met[met["kind"] == name]
        return reads.merge(made[["wafer_uid", column]], on="wafer_uid")

    def depth(self) -> pd.DataFrame:
        """Etch-depth readings with chamber, etch end and ``depth_resid``.

        ``depth_dev`` is the reading over its product's median of earlier readings,
        minus 1. ``depth_resid`` removes each chamber's wet-clean cycle: a quadratic in
        hours since the chamber's last wet clean, fitted only on readings known by the
        start of the current day (refitted daily; item 46) and never extrapolated:
        hours outside a chamber's fitted range use the range's edge. New readings are
        joined once and kept, so each call costs only the new rows and the daily fit.
        """
        met = self.table("metrology")
        if len(met) > self._depth_seen:
            new = met.iloc[self._depth_seen :]
            self._depth_seen = len(met)
            self._join(new[new["kind"] == "etch_depth"])
        out = self._depth
        if out.empty:
            return out
        fit_until = math.floor(self.now_h() / 24.0) * 24.0
        if self._fits[0] != fit_until:
            self._fits = (fit_until, self._fit(out[out["known_at_h"] <= fit_until]))
        fits = self._fits[1]
        a, b, c, lo, hi = (
            out["chamber_id"].map({k: v[i] for k, v in fits.items()}) for i in range(5)
        )
        x = out["since_clean_h"].clip(lo.fillna(-math.inf), hi.fillna(math.inf))
        a, b, c = a.fillna(0.0), b.fillna(0.0), c.fillna(0.0)
        return out.assign(depth_resid=out["depth_dev"] - (a * x + b) * x - c)

    def _join(self, reads: pd.DataFrame) -> None:
        """Add new depth readings: chamber, product, etch end, deviation, clean age."""
        sensor = self.table("sensor")
        if reads.empty or sensor.empty:
            return
        wafers = sensor[["wafer_uid", "chamber_id", "product", "end_h"]]
        new = reads.merge(wafers, on="wafer_uid")
        devs = []
        for product, value in zip(new["product"], new["mean_um"], strict=True):
            earlier = self._by_product.setdefault(product, [])
            devs.append(value / np.median(earlier) - 1.0 if earlier else 0.0)
            earlier.append(value)
        new = new.assign(depth_dev=devs, since_clean_h=self._since_clean(new))
        self._depth = (
            pd.concat([self._depth, new], ignore_index=True)
            if len(self._depth)
            else new
        )

    @staticmethod
    def _fit(past: pd.DataFrame) -> dict[str, np.ndarray]:
        """Per chamber: quadratic coefficients (or a constant with few points), then
        the fitted range of hours since clean."""
        fits = {}
        for chamber, group in past.groupby("chamber_id"):
            x, dev = group["since_clean_h"], group["depth_dev"]
            coef = (
                np.polyfit(x, dev, 2)
                if len(group) >= MIN_FIT_POINTS
                else np.array([0.0, 0.0, dev.median()])
            )
            fits[chamber] = np.append(coef, [x.min(), x.max()])
        return fits

    def _since_clean(self, out: pd.DataFrame) -> np.ndarray:
        """Hours from each wafer's chamber's last wet-clean end to its etch end (time
        from the run start if the chamber has no clean yet), capped at 500 h."""
        maint = self.table("maintenance")
        cleans = maint[maint["kind"] == "wet_clean"] if len(maint) else maint
        result = np.zeros(len(out))
        for k, (chamber, etch) in enumerate(
            zip(out["chamber_id"], out["end_h"], strict=True)
        ):
            ends = (
                cleans["end_h"][cleans["chamber_id"] == chamber] if len(cleans) else []
            )
            last = max((e for e in ends if e <= etch), default=0.0)
            result[k] = min(max(etch - last, 0.0), 500.0)
        return result
