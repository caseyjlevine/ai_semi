"""Defect-map features WM2 reads: local copies of the old ``ai_semi.data_api``
``decode_wafer_map`` and ``ai_semi.tools.defects`` ``polar_features``, unchanged."""

from __future__ import annotations

import numpy as np

MAP_SIZE = 32
RADIAL_BINS = 5
ANGULAR_BINS = 8


def decode_wafer_map(packed: bytes, size: int) -> np.ndarray:
    """Unpack a released defect map into a ``size`` x ``size`` boolean array."""
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[: size * size]
    return bits.reshape(size, size).astype(bool)


def _grid(size: int = MAP_SIZE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers = (np.arange(size) + 0.5) / size * 2.0 - 1.0
    xx, yy = np.meshgrid(centers, centers)
    radius, angle = np.hypot(xx, yy), np.arctan2(yy, xx)
    return radius, angle, radius <= 0.95


def polar_features(maps: np.ndarray) -> np.ndarray:
    """Failed-die fraction per radial x angular sector, plus overall fraction.

    Args:
        maps: Wafers x 32 x 32 booleans.

    Returns:
        Wafers x (RADIAL_BINS * ANGULAR_BINS + RADIAL_BINS + 1) features.
    """
    radius, angle, area = _grid(maps.shape[-1])
    r_bin = np.minimum((radius / 0.95 * RADIAL_BINS).astype(int), RADIAL_BINS - 1)
    a_bin = ((angle + np.pi) / (2 * np.pi) * ANGULAR_BINS).astype(int) % ANGULAR_BINS
    flat = maps.reshape(len(maps), -1).astype(float)
    feats = []
    for r in range(RADIAL_BINS):
        ring = (r_bin == r) & area
        feats.append(flat[:, ring.ravel()].mean(axis=1))
        for a in range(ANGULAR_BINS):
            cell = (ring & (a_bin == a)).ravel()
            feats.append(
                flat[:, cell].mean(axis=1) if cell.any() else np.zeros(len(maps))
            )
    feats.append(flat[:, area.ravel()].mean(axis=1))
    return np.column_stack(feats)
