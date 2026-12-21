from __future__ import annotations

import hashlib

import numpy as np

from .imaging import LIGHTING_CONDITIONS

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError("OpenCV is required for the synthetic camera") from exc

DEFECT_TYPES = ("scratch", "dent", "crack", "stain", "chip")


def _seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _draw_product(rng: np.random.Generator, size: int, label: str) -> np.ndarray:
    img = np.full((size, size, 3), (54, 56, 58), dtype=np.uint8)
    # Conveyor texture.
    texture = rng.normal(0, 4, (size, size, 1)).astype(np.float32)
    img = np.clip(img.astype(np.float32) + texture, 0, 255).astype(np.uint8)
    for y in range(0, size, 18):
        cv2.line(img, (0, y), (size, y), (48, 50, 52), 1, cv2.LINE_AA)

    center = (size // 2, size // 2)
    radius = int(size * 0.34)
    base = int(rng.integers(142, 172))
    # Soft shadow.
    shadow = np.zeros_like(img)
    cv2.circle(shadow, (center[0] + 5, center[1] + 7), radius + 4, (20, 20, 20), -1)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 9)
    img = np.clip(img.astype(np.float32) - shadow.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)

    # Metal disc with a shaded rim.
    cv2.circle(img, center, radius, (base, base, base), -1, cv2.LINE_AA)
    for step in range(radius, 0, -2):
        shade = int(base - 22 + 34 * (step / radius) ** 2)
        cv2.circle(img, center, step, (shade, shade, shade), 1, cv2.LINE_AA)
    rim = int(rng.integers(175, 205))
    cv2.circle(img, center, radius, (rim, rim, rim), 2, cv2.LINE_AA)
    cv2.circle(img, center, int(radius * 0.23), (52, 54, 55), -1, cv2.LINE_AA)
    cv2.circle(img, center, int(radius * 0.23), (95, 96, 96), 2, cv2.LINE_AA)

    # Machining marks and specular highlight.
    for _ in range(10):
        angle = rng.uniform(0, 2 * np.pi)
        r0 = rng.uniform(radius * 0.28, radius * 0.9)
        r1 = min(radius - 3, r0 + rng.uniform(2, 10))
        p0 = (int(center[0] + r0 * np.cos(angle)), int(center[1] + r0 * np.sin(angle)))
        p1 = (int(center[0] + r1 * np.cos(angle)), int(center[1] + r1 * np.sin(angle)))
        cv2.line(img, p0, p1, (base + 4, base + 4, base + 4), 1, cv2.LINE_AA)
    cv2.ellipse(
        img,
        (center[0] - radius // 4, center[1] - radius // 3),
        (radius // 3, radius // 5),
        -35,
        0,
        360,
        (base + 26, base + 26, base + 26),
        2,
        cv2.LINE_AA,
    )

    if label == "defective":
        defect = DEFECT_TYPES[int(rng.integers(0, len(DEFECT_TYPES)))]
        _draw_defect(img, rng, center, radius, defect)
        if rng.random() < 0.25:
            other = DEFECT_TYPES[int(rng.integers(0, len(DEFECT_TYPES)))]
            if other != defect:
                _draw_defect(img, rng, center, radius, other)
    return img


def _draw_defect(
    img: np.ndarray,
    rng: np.random.Generator,
    center: tuple[int, int],
    radius: int,
    defect: str,
) -> None:
    cx, cy = center
    if defect == "scratch":
        angle = rng.uniform(0, np.pi)
        length = rng.uniform(radius * 1.0, radius * 1.6)
        mx = cx + rng.uniform(-radius * 0.2, radius * 0.2)
        my = cy + rng.uniform(-radius * 0.2, radius * 0.2)
        p0 = (int(mx - length / 2 * np.cos(angle)), int(my - length / 2 * np.sin(angle)))
        p1 = (int(mx + length / 2 * np.cos(angle)), int(my + length / 2 * np.sin(angle)))
        cv2.line(img, p0, p1, (30, 32, 35), int(rng.integers(2, 5)), cv2.LINE_AA)
        cv2.line(img, p0, p1, (235, 235, 235), 1, cv2.LINE_AA)
    elif defect == "dent":
        axes = (int(rng.uniform(11, 20)), int(rng.uniform(8, 15)))
        pos = (
            int(cx + rng.uniform(-radius * 0.5, radius * 0.5)),
            int(cy + rng.uniform(-radius * 0.5, radius * 0.5)),
        )
        cv2.ellipse(img, pos, axes, rng.uniform(0, 180), 0, 360, (58, 60, 62), -1, cv2.LINE_AA)
        cv2.ellipse(
            img,
            (pos[0] - 2, pos[1] - 2),
            (axes[0] // 2, axes[1] // 2),
            0,
            0,
            360,
            (205, 205, 205),
            1,
            cv2.LINE_AA,
        )
    elif defect == "crack":
        angle = rng.uniform(0, 2 * np.pi)
        x, y = cx + radius * 0.7 * np.cos(angle), cy + radius * 0.7 * np.sin(angle)
        points = [(int(x), int(y))]
        for _ in range(5):
            angle += rng.uniform(-0.7, 0.7)
            x += rng.uniform(6, 12) * np.cos(angle)
            y += rng.uniform(6, 12) * np.sin(angle)
            points.append((int(x), int(y)))
        cv2.polylines(img, [np.asarray(points, np.int32)], False, (25, 25, 28), 3, cv2.LINE_AA)
    elif defect == "stain":
        pos = (
            int(cx + rng.uniform(-radius * 0.55, radius * 0.55)),
            int(cy + rng.uniform(-radius * 0.55, radius * 0.55)),
        )
        axes = (int(rng.uniform(12, 24)), int(rng.uniform(9, 18)))
        overlay = img.copy()
        cv2.ellipse(overlay, pos, axes, rng.uniform(0, 180), 0, 360, (45, 42, 32), -1, cv2.LINE_AA)
        img[:] = cv2.addWeighted(overlay, 0.75, img, 0.25, 0)
    elif defect == "chip":
        angle = rng.uniform(0, 2 * np.pi)
        pos = (int(cx + radius * np.cos(angle)), int(cy + radius * np.sin(angle)))
        size = int(rng.uniform(8, 14))
        cv2.circle(img, pos, size, (52, 54, 56), -1, cv2.LINE_AA)
        cv2.circle(img, pos, size, (20, 20, 22), 2, cv2.LINE_AA)


def _apply_lighting(img: np.ndarray, lighting: str, rng: np.random.Generator) -> np.ndarray:
    if lighting not in LIGHTING_CONDITIONS:
        raise ValueError(f"unknown lighting {lighting!r}; choose {LIGHTING_CONDITIONS}")
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(w - 1, 1)
    ny = yy / max(h - 1, 1)
    vignette = 1.05 - 0.25 * ((nx - 0.5) ** 2 + (ny - 0.5) ** 2) * 4
    if lighting == "bright":
        illum = vignette * 1.72
        out = img.astype(np.float32) * illum[..., None]
        bloom = cv2.GaussianBlur(out, (0, 0), 6)
        out = out + 0.10 * bloom
    elif lighting == "dim":
        illum = vignette * 0.38
        out = img.astype(np.float32) * illum[..., None]
        noise = rng.normal(0, 8.0, out.shape)
        out = out + noise
    elif lighting == "side":
        gradient = 0.32 + 1.25 * nx
        illum = gradient * (0.95 + 0.1 * (1.0 - ny))
        out = img.astype(np.float32) * illum[..., None]
        # Directional shadow on the far side.
        shadow = np.clip((nx - 0.55) * 0.9, 0, 1)[..., None]
        out = out * (1.0 - 0.35 * shadow)
    else:
        illum = vignette * 0.95
        out = img.astype(np.float32) * illum[..., None]
        out = out + rng.normal(0, 2.5, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def generate_product_image(
    item_id: str,
    label: str,
    lighting: str,
    *,
    variant: int = 0,
    size: int = 160,
) -> np.ndarray:
    """Deterministic synthetic product frame for demos and tests."""
    if label not in {"good", "defective"}:
        raise ValueError("label must be good or defective")
    rng = np.random.default_rng(_seed(item_id, variant))
    img = _draw_product(rng, size, label)
    return _apply_lighting(img, lighting, rng)
