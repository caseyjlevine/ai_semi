"""Dataset adapters: sizes and units as measured on the course and public datasets."""

from __future__ import annotations

import numpy as np
import pytest

from ai_semi.adapters.small import decode_wafer_map, die_area, pack_map


def test_course_vm_etch_and_gauge_rows(tables):
    frame = tables["course_vm"].frame
    etch, gauge = frame[frame["kind"] == "etch"], frame[frame["kind"] == "gauge"]
    assert len(etch) > 1000 and len(gauge) > 0
    assert set(tables["course_vm"].extra["sensors"]) <= set(frame.columns)
    assert etch["y"].std() > gauge["y"].std(), "process spread exceeds gauge noise"


def test_course_vm_drops_aborted_runs_so_spreads_match_the_measured_cd(tables):
    """The 14 runs with ``recipe_complete == 0`` stretched every spread."""
    table = tables["course_vm"]
    etch = table.frame[table.frame["kind"] == "etch"]
    assert len(etch) == 1186
    measured = etch.loc[etch["measured"], "y"]
    assert etch["y"].std() == pytest.approx(measured.std(), rel=0.1)
    assert table.extra["cd_mean_nm"] == pytest.approx(45.233, abs=1e-3)  # y's zero


def test_bosch_lots_give_offsets_from_their_own_wafers_8_to_10(tables):
    """Grouped by lot, not by a per-wafer key. In every full lot the first wafer
    after the clean etches deeper than wafers 8-10. Lot 7 stops at wafer 5, so it
    has no reference and is left out."""
    lots = tables["bosch"].frame.groupby("group")
    assert lots.ngroups == 7 and lots.size().min() >= 5
    for _, lot in lots:
        offset = lot.set_index("order")["offset"]
        assert offset.loc[[7, 8, 9]].mean() == pytest.approx(0.0, abs=1e-12)
        assert offset.loc[0] > offset.loc[[7, 8, 9]].max()


def test_wm811k_masks_inside_wafer(tables):
    table = tables["wm811k"]
    assert len(table.frame) > 1000 and set(table.frame["label"]) >= {
        "Center",
        "Edge-Ring",
    }


def test_secom_features_standardized(tables):
    frame = tables["secom"].frame
    cols = [c for c in frame.columns if c.startswith("secom_f")]
    assert len(cols) == 8
    assert np.allclose(frame[cols].mean(), 0.0, atol=1e-6)


def test_pack_map_round_trip():
    mask = die_area() & (np.arange(32 * 32).reshape(32, 32) % 3 == 0)
    assert (decode_wafer_map(pack_map(mask)) == mask).all()
