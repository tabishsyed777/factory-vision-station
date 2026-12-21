from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .camera import FrameSource
from .config import Config
from .decision import decide
from .imaging import (
    draw_overlay,
    estimate_lighting,
    preprocess_image,
    save_image,
)
from .inspector import InspectorEvent, InspectorStore
from .model import TinyCNN

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError("OpenCV is required for the station") from exc


@dataclass
class StationResult:
    frame_id: str
    item_id: str
    lighting: str
    outcome: str
    score: float
    latency_ms: float
    saved_path: str | None = None
    event_id: str | None = None


class Station:
    def __init__(
        self,
        *,
        config: Config,
        display: bool | None = None,
        lighting: str | None = None,
        item_id: str = "live",
        pass_threshold: float | None = None,
        reject_threshold: float | None = None,
        save_uncertain: bool = True,
    ):
        self.config = config
        self.data_dir = Path(config.station.data_dir)
        self.model, self.metadata = TinyCNN.load(config.station.model_path)
        self.input_size = int(self.metadata["input_size"])
        self.mean = float(self.metadata["mean"])
        self.std = float(self.metadata["std"])
        self.pass_threshold = float(
            pass_threshold
            if pass_threshold is not None
            else self.metadata.get("pass_threshold", config.decision.pass_threshold)
        )
        self.reject_threshold = float(
            reject_threshold
            if reject_threshold is not None
            else self.metadata.get("reject_threshold", config.decision.reject_threshold)
        )
        self.display = config.station.display if display is None else display
        self.lighting = lighting or config.station.lighting
        self.item_id = item_id
        self.save_uncertain = save_uncertain
        self.inspector = InspectorStore(self.data_dir) if save_uncertain else None
        # Warm up lazy NumPy/OpenCV allocations so the first displayed frame is
        # not an outlier in latency measurements.
        warm = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        self.model.predict_proba(
            preprocess_image(warm, self.input_size, mean=self.mean, std=self.std)
        )

    def process(self, frame: np.ndarray) -> StationResult:
        start = time.perf_counter()
        tensor = preprocess_image(frame, self.input_size, mean=self.mean, std=self.std)
        score = float(self.model.predict_proba(tensor)[0])
        decision = decide(score, self.pass_threshold, self.reject_threshold)
        latency_ms = (time.perf_counter() - start) * 1000.0
        lighting = estimate_lighting(frame) if self.lighting == "auto" else self.lighting
        frame_id = uuid.uuid4().hex
        saved_path: str | None = None
        event_id: str | None = None
        if decision.outcome == "uncertain" and self.inspector is not None:
            rel_path = Path(self.config.station.uncertain_dir) / f"{frame_id}.png"
            save_image(self.data_dir / rel_path, frame)
            event = InspectorEvent.create(
                frame_id=frame_id,
                frame_path=str(rel_path),
                item_id=self.item_id,
                lighting=lighting,
                score=score,
                pass_threshold=self.pass_threshold,
                reject_threshold=self.reject_threshold,
                source="station",
            )
            self.inspector.enqueue(event)
            saved_path = str(rel_path)
            event_id = event.event_id
        elif decision.outcome == "reject" and self.config.station.save_rejects:
            rel_path = Path(self.config.station.uncertain_dir).parent / "rejects" / f"{frame_id}.png"
            save_image(self.data_dir / rel_path, frame)
            saved_path = str(rel_path)
        return StationResult(
            frame_id=frame_id,
            item_id=self.item_id,
            lighting=lighting,
            outcome=decision.outcome,
            score=score,
            latency_ms=latency_ms,
            saved_path=saved_path,
            event_id=event_id,
        )

    def run(
        self,
        source: FrameSource,
        *,
        max_frames: int | None = None,
        on_result: Callable[[StationResult], None] | None = None,
    ) -> list[StationResult]:
        results: list[StationResult] = []
        show = self.display
        try:
            while max_frames is None or len(results) < max_frames:
                frame = source.read()
                if frame is None:
                    break
                result = self.process(frame)
                results.append(result)
                if on_result is not None:
                    on_result(result)
                if show:
                    overlay = draw_overlay(
                        frame,
                        outcome=result.outcome,
                        score=result.score,
                        pass_threshold=self.pass_threshold,
                        reject_threshold=self.reject_threshold,
                        latency_ms=result.latency_ms,
                        lighting=result.lighting,
                    )
                    try:
                        cv2.imshow("Factory Vision Station", overlay)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            break
                    except cv2.error:
                        show = False
        finally:
            source.close()
            if self.display:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass
        return results
