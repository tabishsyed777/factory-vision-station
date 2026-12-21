from __future__ import annotations

import json
import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import file_lock, utc_now

DECISION_LABELS = ("good", "defective", "unusable")


@dataclass(frozen=True)
class InspectorEvent:
    event_id: str
    frame_id: str
    frame_path: str
    item_id: str
    lighting: str
    score: float
    pass_threshold: float
    reject_threshold: float
    created_at: str
    source: str = "station"
    notes: str = ""

    @classmethod
    def create(
        cls,
        *,
        frame_id: str,
        frame_path: str,
        item_id: str,
        lighting: str,
        score: float,
        pass_threshold: float,
        reject_threshold: float,
        source: str = "station",
        notes: str = "",
    ) -> InspectorEvent:
        return cls(
            event_id=uuid.uuid4().hex,
            frame_id=frame_id,
            frame_path=frame_path,
            item_id=item_id,
            lighting=lighting,
            score=float(score),
            pass_threshold=float(pass_threshold),
            reject_threshold=float(reject_threshold),
            created_at=utc_now(),
            source=source,
            notes=notes,
        )

    def resolve(self, data_dir: str | Path) -> Path:
        path = Path(self.frame_path)
        return path if path.is_absolute() else Path(data_dir) / path


@dataclass(frozen=True)
class InspectorDecision:
    event_id: str
    label: str
    note: str = ""
    inspector: str = ""
    decided_at: str = ""

    def __post_init__(self) -> None:
        if self.label not in DECISION_LABELS:
            raise ValueError(f"label must be one of {DECISION_LABELS}")


class InspectorStore:
    """Append-only queue and human decisions for later retraining."""

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.dir = self.data_dir / "inspector"
        self.queue_path = self.dir / "queue.jsonl"
        self.decisions_path = self.dir / "decisions.jsonl"
        self.lock_path = self.dir / ".inspector.lock"

    def _read_jsonl(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        rows: list[dict] = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL: {exc}") from exc
        return rows

    def _append_jsonl(self, path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, sort_keys=True) + "\n"
        with file_lock(self.lock_path), path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()

    def events(self) -> list[InspectorEvent]:
        return [InspectorEvent(**row) for row in self._read_jsonl(self.queue_path)]

    def decisions(self) -> dict[str, InspectorDecision]:
        out: dict[str, InspectorDecision] = {}
        for row in self._read_jsonl(self.decisions_path):
            decision = InspectorDecision(**row)
            out[decision.event_id] = decision
        return out

    def pending(self) -> list[InspectorEvent]:
        decided = self.decisions()
        return [event for event in self.events() if event.event_id not in decided]

    def enqueue(self, event: InspectorEvent) -> InspectorEvent:
        with file_lock(self.lock_path):
            existing = self._read_jsonl(self.queue_path)
            if any(row.get("event_id") == event.event_id for row in existing):
                return event
            line = json.dumps(asdict(event), sort_keys=True) + "\n"
            self.queue_path.parent.mkdir(parents=True, exist_ok=True)
            with self.queue_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
        return event

    def record_decision(
        self,
        event_id: str,
        label: str,
        *,
        note: str = "",
        inspector: str = "",
        replace: bool = False,
    ) -> InspectorDecision:
        if label not in DECISION_LABELS:
            raise ValueError(f"label must be one of {DECISION_LABELS}")
        if not any(event.event_id == event_id for event in self.events()):
            raise KeyError(f"unknown inspector event: {event_id}")
        with file_lock(self.lock_path):
            current = self.decisions()
            if event_id in current and not replace:
                raise ValueError(f"event already decided: {event_id}")
            decision = InspectorDecision(
                event_id=event_id,
                label=label,
                note=note,
                inspector=inspector,
                decided_at=utc_now(),
            )
            line = json.dumps(asdict(decision), sort_keys=True) + "\n"
            self.decisions_path.parent.mkdir(parents=True, exist_ok=True)
            with self.decisions_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
        return decision

    def decided_events(self) -> Iterable[tuple[InspectorEvent, InspectorDecision]]:
        by_id = {event.event_id: event for event in self.events()}
        for event_id, decision in self.decisions().items():
            event = by_id.get(event_id)
            if event is not None:
                yield event, decision

    def stats(self) -> dict[str, int]:
        events = self.events()
        decisions = self.decisions()
        return {
            "queued": len(events),
            "pending": sum(1 for event in events if event.event_id not in decisions),
            "decided": sum(1 for event in events if event.event_id in decisions),
            "good": sum(1 for d in decisions.values() if d.label == "good"),
            "defective": sum(1 for d in decisions.values() if d.label == "defective"),
            "unusable": sum(1 for d in decisions.values() if d.label == "unusable"),
        }
