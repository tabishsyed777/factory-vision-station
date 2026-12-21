from __future__ import annotations

from collections import defaultdict

from factory_vision.dataset import FrameRecord, manifest_summary, records_for_split, split_records


def _records() -> list[FrameRecord]:
    records = []
    for label in ("good", "defective"):
        for item in range(6):
            for lighting in ("bright", "dim", "side"):
                records.append(
                    FrameRecord(
                        frame_id=f"{label}-{item}-{lighting}",
                        path=f"raw/{label}-{item}-{lighting}.png",
                        item_id=f"{label}-item-{item}",
                        label=label,
                        lighting=lighting,
                    )
                )
    return records


def test_split_is_grouped_by_item():
    records = split_records(_records(), test_fraction=0.25, val_fraction=0.25, seed=7)
    seen = defaultdict(set)
    for record in records:
        seen[record.item_id].add(record.split)
    assert all(len(splits) == 1 for splits in seen.values())
    assert {next(iter(s)) for s in seen.values()} == {"train", "val", "test"}
    assert len(records_for_split(records, "test")) > 0


def test_manifest_summary_counts():
    records = split_records(_records(), test_fraction=0.2, val_fraction=0.2, seed=1)
    summary = manifest_summary(records)
    assert sum(sum(v.values()) for v in summary.values()) == len(records)
    assert summary["test"]["good"] > 0
    assert summary["test"]["defective"] > 0
