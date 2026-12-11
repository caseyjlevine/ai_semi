"""Inspect-and-repair mixing shared by WM0, WM1 and WM2."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wm2.wm2_repair import mix_repair, out_of_spec_prob


def test_mix_repair_weights_outcomes_by_belief():
    assert math.isclose(mix_repair(0.25, 10.0, 30.0), 0.25 * 10 + 0.75 * 30)
    assert mix_repair(0.0, 10.0, 30.0) == 30.0
    assert mix_repair(1.0, 10.0, 30.0) == 10.0
    with pytest.raises(ValueError, match="p_repair"):
        mix_repair(1.5, 10.0, 30.0)


def test_out_of_spec_prob_hand_computed():
    # 4 samples x 2 hours x 4 nodes; the other nodes' median is 0.125 throughout
    # (binary-exact values, so the threshold tie is exact).
    fail = np.full((4, 2, 4), 0.125)
    fail[0, 1, 0] = 0.5  # +0.375 at hour 1: out of spec
    fail[1, 0, 0] = 0.375  # +0.25 at hour 0: exactly the threshold counts
    fail[2, :, 0] = 0.25  # +0.125 at both hours: not
    assert math.isclose(out_of_spec_prob(fail, 0, 0.25), 2 / 4)
    assert out_of_spec_prob(fail, 1, 0.25) == 0.0
    with pytest.raises(ValueError, match="nodes"):
        out_of_spec_prob(np.zeros((2, 2, 1)), 0, 0.05)
