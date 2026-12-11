"""Small dataclasses that pass between the parts of a run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

SOURCES = (
    "lot_history",
    "dep",
    "sensor",
    "litho",
    "metrology",
    "defect",
    "sort",
    "maintenance",
)


FAULT_FOUND = "repaired"  # the one verdict with a fault; any other: a wrong inspection


class InfrastructureError(RuntimeError):
    """The run itself is broken (sandbox, LLM server, simulator): stop loudly."""


@dataclass
class Row:
    """One released value set: its source, when it became known (h), its columns."""

    source: str
    known_at_h: float
    values: dict[str, Any]


@dataclass
class Request:
    """A method's request: inspect an entity or measure wafers.

    Attributes:
        kind: "inspect" or "metrology".
        entity_type: etch_chamber, dep_tool, scanner, metrology_tool or supplier.
        entity_id: Released ID of the entity.
        p_real: The method's probability that the lead is real, 0-1.
        wafers_at_risk: Wafers lost if nothing is done (set by the ranker).
        evidence: Small JSON-ready summary of why.
        uids: Wafer IDs (metrology).
    """

    kind: str
    entity_type: str = ""
    entity_id: str = ""
    p_real: float = 0.0
    wafers_at_risk: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)
    uids: list[str] = field(default_factory=list)


@dataclass
class Decision:
    """What ``Method.step`` returns: requests in rank order and thinking time (s)."""

    requests: list[Request] = field(default_factory=list)
    think_s: float = 0.0


@dataclass
class Action:
    """What the engineer or orchestrator asks the source to do, at ``at_h``."""

    kind: str  # hold | inspect | metrology
    entity_type: str = ""
    entity_id: str = ""
    at_h: float = 0.0
    until_h: float = 0.0
    uids: list[str] = field(default_factory=list)
    request_id: int = 0


@dataclass
class Table:
    """One adapter's output: a DataFrame in the shared shape plus provenance.

    ``frame`` has ``dataset``, ``kind``, ``group``, ``order`` and ``label`` columns plus
    value columns (``known_at_h`` where the dataset has times). ``extra`` holds arrays
    that are not columns (wafer-map masks).
    """

    name: str
    frame: pd.DataFrame
    provenance: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)


# The line's five data roles: fab/ reads roles, never dataset names;
# ``configs/fab.toml [pools.roles]`` names the table that fills each. Per role, the
# value columns and ``extra`` keys a table needs besides the shared shape:
# - etch: ``kind`` "etch" rows by ``group`` (a source chamber) in ``order``, with the
#   ``extra["sensors"]`` columns, ``y`` (CD as a fraction off ``extra["cd_mean_nm"]``),
#   ``wafers_since_clean`` and ``measured``; ``kind`` "gauge" rows give the gauges'
#   ``y`` spread.
# - after_clean: ``offset``, a fraction off the lot's settled wafers, by ``group`` (a
#   lot) and ``order`` (wafers after the clean); the line adds it to the etch value.
# - dep: the ``extra["values"]`` columns, rows in time order.
# - maps: ``label`` (the pattern class); ``extra["masks"]`` (n, size, size) booleans
#   and ``extra["area"]``, the dies inside the edge.
# - sort: the ``extra["values"]`` columns, released on each wafer's sort row.
ROLES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "etch": (("y", "wafers_since_clean", "measured"), ("sensors", "cd_mean_nm")),
    "after_clean": (("offset",), ()),
    "dep": ((), ("values",)),
    "maps": ((), ("masks", "area")),
    "sort": ((), ("values",)),
}


@dataclass
class Reply:
    """One LLM reply: text, tool calls, tokens, cache key and thinking time."""

    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    gen_tokens: int = 0
    cache_key: str = ""
    think_s: float = 0.0  # thinking time charged on the fab clock, s
    context_tokens: int = 0  # the whole prompt, as the server counted it
    thinking: str = ""  # the model's reasoning, kept for the transcript
    cut: bool = False  # stopped at the output cap by agy's reader
