from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover - exercised on machines without OpenCV
    raise ImportError(
        "OpenCV is required. Install opencv-python (display) or "
        "opencv-python-headless (headless/Pi): pip install '.[headless]'"
    ) from exc

LIGHTING_CONDITIONS = ("normal", "bright", "dim", "side")
OUTCOME_COLORS = {
    "pass": (40, 190, 40),
    "reject": (30, 30, 220),
    "uncertain": (0, 165, 255),
}


def read_image(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return image


def save_image(path: str | Path, image: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write image: {path}")
    return path


def center_crop_square(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return image[y0 : y0 + side, x0 : x0 + side]


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalized_gray(
    image: np.ndarray,
    input_size: int,
    *,
    use_clahe: bool = True,
) -> np.ndarray:
    """Square-crop, resize, optionally equalise illumination, return [0, 1]."""
    gray = to_gray(center_crop_square(image))
    gray = cv2.resize(gray, (input_size, input_size), interpolation=cv2.INTER_AREA)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    return gray.astype(np.float32) / 255.0


def preprocess_image(
    image: np.ndarray,
    input_size: int,
    *,
    mean: float | None = None,
    std: float | None = None,
    use_clahe: bool = True,
) -> np.ndarray:
    """Return a float32 CHW tensor with a batch dimension of one."""
    arr = normalized_gray(image, input_size, use_clahe=use_clahe)
    if mean is not None and std is not None:
        arr = (arr - float(mean)) / max(float(std), 1e-6)
    return arr[np.newaxis, np.newaxis, :, :]


def dataset_mean_std(
    images: Iterable[np.ndarray],
    input_size: int,
    *,
    use_clahe: bool = True,
) -> tuple[float, float]:
    values = [
        normalized_gray(image, input_size, use_clahe=use_clahe).ravel()
        for image in images
    ]
    if not values:
        return 0.5, 0.25
    stacked = np.concatenate(values)
    return float(stacked.mean()), float(max(stacked.std(), 1e-3))


def estimate_lighting(image: np.ndarray) -> str:
    """Cheap heuristic used to tag production frames when lighting is 'auto'."""
    gray = to_gray(image).astype(np.float32)
    mean = float(gray.mean())
    w = gray.shape[1]
    if w >= 8:
        left = float(gray[:, : w // 2].mean())
        right = float(gray[:, w // 2 :].mean())
    else:
        left = right = mean
    side_score = abs(left - right) / 255.0
    if side_score > 0.12:
        return "side"
    if mean < 60:
        return "dim"
    if mean > 135:
        return "bright"
    return "normal"


def augment_image(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small geometric/photometric augmentation suitable for defect screening."""
    out = image
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    if rng.random() < 0.25:
        out = cv2.flip(out, 0)

    h, w = out.shape[:2]
    if rng.random() < 0.8:
        angle = float(rng.uniform(-7.0, 7.0))
        scale = float(rng.uniform(0.94, 1.06))
        rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        out = cv2.warpAffine(
            out,
            rot,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    if rng.random() < 0.7:
        gain = float(rng.uniform(0.82, 1.18))
        bias = float(rng.uniform(-12.0, 12.0))
        out = np.clip(out.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)

    if rng.random() < 0.35:
        noise = rng.normal(0.0, 4.0, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if rng.random() < 0.2:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def draw_overlay(
    frame: np.ndarray,
    *,
    outcome: str,
    score: float,
    pass_threshold: float,
    reject_threshold: float,
    latency_ms: float,
    lighting: str,
) -> np.ndarray:
    out = frame.copy()
    color = OUTCOME_COLORS.get(outcome, (255, 255, 255))
    text = f"{outcome.upper()}  p={score:.2f}  {latency_ms:.0f} ms"
    detail = f"pass<={pass_threshold:.2f} reject>={reject_threshold:.2f}  light={lighting}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 64), (20, 20, 20), -1)
    cv2.putText(out, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    cv2.putText(out, detail, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
    return out
