from __future__ import annotations

from typing import Protocol

import numpy as np

from .synth import generate_product_image

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError("OpenCV is required for camera capture") from exc


class FrameSource(Protocol):
    def read(self) -> np.ndarray | None: ...

    def close(self) -> None: ...


class OpenCVCameraSource:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, warmup: int = 5):
        self.capture = cv2.VideoCapture(index)
        if not self.capture.isOpened():
            raise RuntimeError(
                f"could not open camera {index}; check the device and permissions"
            )
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(max(warmup, 0)):
            self.capture.read()

    def read(self) -> np.ndarray | None:
        ok, frame = self.capture.read()
        return frame if ok else None

    def close(self) -> None:
        self.capture.release()


class SyntheticProductSource:
    """Camera stand-in for demos, tests and headless CI."""

    def __init__(
        self,
        *,
        label: str = "defective",
        lighting: str = "normal",
        item_id: str = "synthetic-item",
        variants: int = 1000,
    ):
        self.label = label
        self.lighting = lighting
        self.item_id = item_id
        self.variants = variants
        self.index = 0

    def read(self) -> np.ndarray | None:
        if self.index >= self.variants:
            return None
        frame = generate_product_image(
            f"{self.item_id}-{self.index}",
            self.label,
            self.lighting,
            variant=self.index,
        )
        self.index += 1
        return frame

    def close(self) -> None:
        return None


def open_source(
    kind: str,
    *,
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    lighting: str = "normal",
    label: str = "defective",
) -> FrameSource:
    if kind == "camera":
        return OpenCVCameraSource(camera_index, width, height)
    if kind == "synthetic":
        return SyntheticProductSource(lighting=lighting, label=label)
    raise ValueError(f"unknown source {kind!r}; choose camera or synthetic")
