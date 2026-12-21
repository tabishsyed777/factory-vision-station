from __future__ import annotations

import pytest

from factory_vision.dataset import FrameRecord
from factory_vision.metrics import evaluate_frames


def _record(frame_id: str, label: str, lighting: str = "bright") -> FrameRecord:
    return FrameRecord(
        frame_id=frame_id,
        path=f"{frame_id}.png",
        item_id=frame_id,
        label=label,
        split="test",
        lighting=lighting,
    )


def test_per_condition_metrics():
    records = [
        _record("g-pass", "good"),
        _record("g-reject", "good"),
        _record("d-pass", "defective"),
        _record("d-uncertain", "defective"),
    ]
    outcomes = ["pass", "reject", "pass", "uncertain"]
    latencies = [10.0, 20.0, 30.0, 40.0]
    report = evaluate_frames(records, outcomes, latencies)
    bright = report["conditions"]["bright"]
    assert bright["frames"] == 4
    assert bright["good_frames"] == 2
    assert bright["defective_frames"] == 2
    assert bright["true_pass"] == 1
    assert bright["false_reject"] == 1
    assert bright["missed_defect"] == 1
    assert bright["uncertain"] == 1
    assert bright["missed_defect_rate"] == pytest.approx(0.5)
    assert bright["false_reject_rate"] == pytest.approx(0.5)
    assert bright["uncertain_rate"] == pytest.approx(0.25)
    assert bright["latency_ms_mean"] == pytest.approx(25.0)
    assert report["missing_required_conditions"] == ["dim", "side"]
