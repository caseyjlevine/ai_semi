"""Feature sign-off: a plug-in runs for real only once its feature is signed off."""

from __future__ import annotations

import tomllib
from typing import Any

from ai_semi.config import CONFIG_DIR

STATUSES = ("built", "signed_off")


def load_features() -> dict[str, dict[str, Any]]:
    """``configs/features.toml``: feature -> classes, description, tests, status."""
    with (CONFIG_DIR / "features.toml").open("rb") as handle:
        features = tomllib.load(handle)
    for name, feature in features.items():
        if feature["status"] not in STATUSES:
            raise ValueError(
                f"feature {name!r} has status {feature['status']!r}; "
                f"expected one of {STATUSES}"
            )
    return features


def check(plugin_names: list[str], dev: bool) -> dict[str, str]:
    """The status of every feature the plug-ins belong to.

    Raises:
        ValueError: A plug-in in no feature, or (unless ``dev``) one not signed off.
    """
    features = load_features()
    owner = {p: f for f, feature in features.items() for p in feature["plugins"]}
    missing = sorted(set(plugin_names) - set(owner))
    if missing:
        raise ValueError(f"plug-ins in no feature of features.toml: {missing}")
    used = {owner[p]: features[owner[p]]["status"] for p in plugin_names}
    unsigned = sorted(f for f, status in used.items() if status != "signed_off")
    if unsigned and not dev:
        raise ValueError(
            f"features not signed off: {unsigned}; "
            "sign off in features.toml or set job.dev = true"
        )
    return used
