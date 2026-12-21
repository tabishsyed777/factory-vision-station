from __future__ import annotations

from collections import Counter, defaultdict

from .dataset import FrameRecord, Manifest
from .inspector import InspectorStore


def apply_inspector_decisions(
    manifest: Manifest,
    store: InspectorStore,
) -> dict[str, int]:
    """Fold human decisions into the manifest without contaminating test items."""
    records = manifest.load()
    item_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record.split in {"train", "val", "test"}:
            item_splits[record.item_id].add(record.split)
    known_ids = {record.frame_id for record in records}

    summary = Counter()
    additions: list[FrameRecord] = []
    for event, decision in store.decided_events():
        if decision.label == "unusable":
            summary["skipped_unusable"] += 1
            continue
        frame_id = f"insp-{event.event_id}"
        if frame_id in known_ids:
            summary["skipped_already_applied"] += 1
            continue
        path = event.resolve(manifest.data_dir)
        if not path.exists():
            summary["skipped_missing_frame"] += 1
            continue
        item_id = event.item_id or f"inspector-{event.event_id[:8]}"
        splits = item_splits.get(item_id, set())
        if "test" in splits:
            summary["skipped_test_item"] += 1
            continue
        if "val" in splits:
            # Keep the item group intact; it is calibration data, not train data.
            split = "val"
            summary["added_to_val"] += 1
        else:
            split = "train"
            summary["added_to_train"] += 1
        additions.append(
            FrameRecord(
                frame_id=frame_id,
                path=event.frame_path,
                item_id=item_id,
                label=decision.label,
                split=split,
                lighting=event.lighting,
                source="inspector",
                notes=f"inspector={decision.inspector}; {decision.note}".strip("; "),
            )
        )
        known_ids.add(frame_id)

    if additions:
        manifest.save([*records, *additions])
    return dict(summary)
