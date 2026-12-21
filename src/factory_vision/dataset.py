from __future__ import annotations

import csv
import re
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from .config import atomic_write_text, file_lock, utc_now
from .imaging import augment_image, preprocess_image, read_image, save_image

LABELS = ("good", "defective")
SPLITS = ("unassigned", "train", "val", "test")
MANIFEST_FIELDS = (
    "frame_id",
    "path",
    "item_id",
    "label",
    "split",
    "lighting",
    "captured_at",
    "source",
    "notes",
)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "item"


@dataclass(frozen=True)
class FrameRecord:
    frame_id: str
    path: str
    item_id: str
    label: str
    split: str = "unassigned"
    lighting: str = "normal"
    captured_at: str = field(default_factory=utc_now)
    source: str = "camera"
    notes: str = ""

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}, got {self.label!r}")
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self.split!r}")

    def resolve(self, data_dir: str | Path) -> Path:
        path = Path(self.path)
        return path if path.is_absolute() else Path(data_dir) / path

    def to_row(self) -> dict[str, str]:
        return {key: str(value) for key, value in asdict(self).items()}

    @classmethod
    def from_row(cls, row: dict[str, str]) -> FrameRecord:
        return cls(
            frame_id=row["frame_id"],
            path=row["path"],
            item_id=row["item_id"],
            label=row["label"],
            split=row.get("split", "unassigned") or "unassigned",
            lighting=row.get("lighting", "normal") or "normal",
            captured_at=row.get("captured_at") or utc_now(),
            source=row.get("source", "camera") or "camera",
            notes=row.get("notes", "") or "",
        )


class Manifest:
    """CSV manifest of every frame, with physical-item IDs for grouped splits."""

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.path = self.data_dir / "manifest.csv"
        self.lock_path = self.data_dir / ".manifest.lock"

    def load(self) -> list[FrameRecord]:
        if not self.path.exists():
            return []
        with self.path.open(newline="", encoding="utf-8") as handle:
            rows = csv.DictReader(handle)
            return [FrameRecord.from_row(row) for row in rows]

    def _write(self, records: Sequence[FrameRecord]) -> None:
        import io

        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_row())
        atomic_write_text(self.path, buffer.getvalue())

    def save(self, records: Sequence[FrameRecord]) -> None:
        with file_lock(self.lock_path):
            self._write(records)

    def append(self, record: FrameRecord) -> FrameRecord:
        with file_lock(self.lock_path):
            records = self.load()
            if any(r.frame_id == record.frame_id for r in records):
                raise ValueError(f"duplicate frame_id: {record.frame_id}")
            records.append(record)
            self._write(records)
        return record

    def update(self, frame_id: str, **changes: str) -> FrameRecord:
        with file_lock(self.lock_path):
            records = self.load()
            for index, record in enumerate(records):
                if record.frame_id == frame_id:
                    updated = replace(record, **changes)
                    records[index] = updated
                    self._write(records)
                    return updated
        raise KeyError(f"unknown frame_id: {frame_id}")

    def remove(self, frame_id: str) -> None:
        with file_lock(self.lock_path):
            records = self.load()
            kept = [r for r in records if r.frame_id != frame_id]
            if len(kept) == len(records):
                raise KeyError(f"unknown frame_id: {frame_id}")
            self._write(kept)

    def get(self, frame_id: str) -> FrameRecord:
        for record in self.load():
            if record.frame_id == frame_id:
                return record
        raise KeyError(f"unknown frame_id: {frame_id}")


def add_frame(
    manifest: Manifest,
    image: np.ndarray,
    *,
    item_id: str,
    label: str,
    lighting: str,
    source: str = "camera",
    notes: str = "",
    split: str = "unassigned",
    subdir: str = "raw",
) -> FrameRecord:
    frame_id = f"{_safe_name(item_id)}-{lighting}-{uuid.uuid4().hex[:10]}"
    rel_path = Path(subdir) / _safe_name(item_id) / f"{frame_id}.png"
    save_image(manifest.data_dir / rel_path, image)
    record = FrameRecord(
        frame_id=frame_id,
        path=str(rel_path),
        item_id=item_id,
        label=label,
        split=split,
        lighting=lighting,
        source=source,
        notes=notes,
    )
    manifest.append(record)
    return record


def _majority_label(records: Sequence[FrameRecord]) -> str:
    counts = Counter(r.label for r in records)
    return counts.most_common(1)[0][0]


def split_records(
    records: Sequence[FrameRecord],
    *,
    test_fraction: float = 0.2,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> list[FrameRecord]:
    """Split by physical item ID so no item can appear in train and test."""
    if not 0 <= test_fraction < 1 or not 0 <= val_fraction < 1:
        raise ValueError("split fractions must be in [0, 1)")
    if test_fraction + val_fraction >= 1:
        raise ValueError("test_fraction + val_fraction must be < 1")
    if not records:
        return []

    groups: dict[str, list[FrameRecord]] = defaultdict(list)
    for record in records:
        groups[record.item_id].append(record)

    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    by_label: dict[str, list[str]] = defaultdict(list)
    for item_id, group in groups.items():
        by_label[_majority_label(group)].append(item_id)

    for item_ids in by_label.values():
        ordered = list(item_ids)
        rng.shuffle(ordered)
        n = len(ordered)
        n_test = n_val = 0
        if n >= 3:
            n_test = max(1, round(n * test_fraction)) if test_fraction > 0 else 0
            n_val = max(1, round(n * val_fraction)) if val_fraction > 0 else 0
            while n_test + n_val > n - 1:
                if n_val >= n_test and n_val > 0:
                    n_val -= 1
                elif n_test > 0:
                    n_test -= 1
        elif n == 2:
            # Keep one item for training; prefer a validation item for
            # calibration when there is not enough data for all three splits.
            if val_fraction > 0:
                n_val = 1
            elif test_fraction > 0:
                n_test = 1
        for index, item_id in enumerate(ordered):
            if index < n_test:
                assignment[item_id] = "test"
            elif index < n_test + n_val:
                assignment[item_id] = "val"
            else:
                assignment[item_id] = "train"

    out = [replace(record, split=assignment[record.item_id]) for record in records]
    assert_group_isolation(out)
    return out


def assert_group_isolation(records: Iterable[FrameRecord]) -> None:
    """Raise if an item ID appears in more than one of train/val/test."""
    item_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record.split in {"train", "val", "test"}:
            item_splits[record.item_id].add(record.split)
    leaked = {item: splits for item, splits in item_splits.items() if len(splits) > 1}
    if leaked:
        detail = ", ".join(f"{item}: {sorted(splits)}" for item, splits in leaked.items())
        raise ValueError(f"item leakage across splits: {detail}")


def records_for_split(records: Iterable[FrameRecord], split: str) -> list[FrameRecord]:
    return [record for record in records if record.split == split]


def load_training_arrays(
    records: Sequence[FrameRecord],
    data_dir: str | Path,
    *,
    input_size: int,
    mean: float | None = None,
    std: float | None = None,
    augment: bool = False,
    rng: np.random.Generator | None = None,
    use_clahe: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Load records as (N, 1, H, W) float32 images, labels, paths and lighting."""
    if not records:
        raise ValueError("no records to load")
    images: list[np.ndarray] = []
    labels: list[float] = []
    paths: list[str] = []
    lighting: list[str] = []
    for record in records:
        image = read_image(record.resolve(data_dir))
        if augment and rng is not None:
            image = augment_image(image, rng)
        tensor = preprocess_image(
            image,
            input_size,
            mean=mean,
            std=std,
            use_clahe=use_clahe,
        )
        images.append(tensor[0])
        labels.append(1.0 if record.label == "defective" else 0.0)
        paths.append(str(record.resolve(data_dir)))
        lighting.append(record.lighting)
    return (
        np.stack(images).astype(np.float32),
        np.asarray(labels, dtype=np.float32),
        paths,
        lighting,
    )


def manifest_summary(records: Sequence[FrameRecord]) -> dict[str, dict[str, int]]:
    summary: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        summary[record.split][record.label] += 1
    return {split: dict(counts) for split, counts in summary.items()}
