"""Inspect-and-repair predictions, shared by every world model in the WM2 gate.

The engineer repairs an entity only if the inspection finds it faulty. No model knows
that in advance, so each predicts with its own belief ``p`` that the entity is out of
spec by the end of the inspection, and the same repair duration:

    lost = p x lost(inspect, repair, reset) + (1 - p) x lost(inspect only)

WM0/WM1 (:func:`wm2.wm2_gate.chamber_predictor`, ``p`` from the tracker's
prognosis) and WM2 (:class:`wm2.wm2_predict.WM2Predictor`, ``p`` from
:func:`out_of_spec_prob`) both call :func:`mix_repair`, so the two treatments cannot
drift apart.
"""

from __future__ import annotations

import numpy as np

REPAIR_KIND = "inspect_repair"


def mix_repair(p_repair: float, lost_repaired: float, lost_unrepaired: float) -> float:
    """Expected wafers lost over whether the inspection finds a fault.

    Args:
        p_repair: The model's probability that the entity is repaired (0 to 1).
        lost_repaired: Expected wafers lost if it is (inspection, repair, reset).
        lost_unrepaired: Expected wafers lost if not (inspection only).

    Returns:
        Expected wafers lost.

    Raises:
        ValueError: If ``p_repair`` is outside [0, 1].
    """
    if not 0.0 <= p_repair <= 1.0:
        raise ValueError(f"p_repair must be in [0, 1], got {p_repair}")
    return p_repair * lost_repaired + (1.0 - p_repair) * lost_unrepaired


def out_of_spec_prob(node_fail: np.ndarray, node: int, threshold: float) -> float:
    """Share of samples in which ``node`` is out of spec at some hour.

    Out of spec means a per-wafer fail probability at least ``threshold`` above the
    median of the other nodes of its type, the same excess-fail threshold WM0/WM1 use
    (``[decisions] loss_start_prob``).

    Args:
        node_fail: Samples (WM2's ensemble members) x hours x nodes: per-wafer fail
            probability of each node, its partners held at a common mix.
        node: The entity's index along the last axis.
        threshold: Excess fail probability that counts as out of spec.

    Returns:
        Probability, 0 to 1.

    Raises:
        ValueError: If ``node_fail`` is not 3-D or has fewer than two nodes.
    """
    node_fail = np.asarray(node_fail, dtype=float)
    if node_fail.ndim != 3 or node_fail.shape[2] < 2:
        raise ValueError(
            f"node_fail must be samples x hours x nodes with >= 2 nodes, "
            f"got shape {node_fail.shape}"
        )
    others = np.delete(node_fail, node, axis=2)
    excess = node_fail[:, :, node] - np.median(others, axis=2)
    return float((excess >= threshold).any(axis=1).mean())
