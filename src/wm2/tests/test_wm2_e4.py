"""E4 harness pieces: in-run lot prior and the shared switch rule."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from wm2.tables import Released
from wm2.wm2_e4 import SwitchLog, inrun_lot_prior


def test_inrun_lot_prior_is_beta_posterior_mean():
    lots = pd.DataFrame(
        {
            "product": ["A1", "A1", "B1", "A1"],
            "supplier": ["s", "s", "s", "s"],
            "fail": [0.2, 0.0, 0.5, np.nan],  # the last lot is not sorted yet
        }
    )
    prior = inrun_lot_prior(lots)
    groups = prior["by_group"]
    assert len(groups) == 2
    a_key = next(k for k in groups if k.endswith("|s") and groups[k] < 0.4)
    assert math.isclose(groups[a_key], (0.2 + 1) / (2 + 2))
    assert math.isclose(prior["overall"], (0.7 + 1) / (3 + 2))
    empty = inrun_lot_prior(lots.iloc[:0])
    assert empty["by_group"] == {} and empty["overall"] == 0.5


def test_switch_turns_on_at_the_shared_sorted_lot_threshold():
    """MVP rule shared with the in-run WM1: enough lots with a sort result."""
    switch = SwitchLog(min_sorted_lots=2)
    one = Released({"sort": pd.DataFrame({"lot_id": ["a", "a"]})})
    two = Released({"sort": pd.DataFrame({"lot_id": ["a", "a", "b"]})})
    assert switch.decide(24.0, Released({})) is False
    assert switch.decide(48.0, one) is False
    assert switch.decide(72.0, two) is True
    assert not switch.on_at(10.0) and not switch.on_at(60.0) and switch.on_at(80.0)
    assert [r["n_sorted_lots"] for r in switch.rows] == [0, 1, 2]
