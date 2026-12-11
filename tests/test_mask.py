"""DataMask hides sources and columns, never IDs, times or verdicts."""

from __future__ import annotations

import pytest

from ai_semi.mask import DataMask
from ai_semi.types import Row


def rows() -> list[Row]:
    sensor = {"wafer_uid": "w", "lot_id": "L", "chamber_id": "C", "rf_mean": 1.0}
    verdict = {"chamber_id": "C", "kind": "engineer_verdict", "verdict": "repaired"}
    return [
        Row("sensor", 1.0, sensor | {"gas_mean": 2.0}),
        Row("defect", 1.0, {"wafer_uid": "w", "defect_count": 3}),
        Row("maintenance", 2.0, verdict),
    ]


def test_mask_drops_sources_and_columns_keeps_ids_and_verdicts():
    given = rows()
    seen = DataMask(["defect", "sensor.rf_mean"]).apply(given)
    assert [r.source for r in seen] == ["sensor", "maintenance"]
    assert set(seen[0].values) == {"wafer_uid", "lot_id", "chamber_id", "gas_mean"}
    assert seen[1].values["verdict"] == "repaired"
    assert given[0].values["rf_mean"] == 1.0  # the released rows are not changed


@pytest.mark.parametrize("hide", [["maintenance"], ["sensor.chamber_id"], ["traces"]])
def test_mask_refuses_verdicts_ids_and_unknown_sources(hide):
    with pytest.raises(ValueError):
        DataMask(hide)
