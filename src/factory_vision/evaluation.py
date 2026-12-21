from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

from .config import atomic_write_text
from .dataset import FrameRecord
from .decision import decide
from .imaging import preprocess_image, read_image
from .metrics import evaluate_frames, report_markdown
from .model import TinyCNN


def evaluate_model(
    records: Sequence[FrameRecord],
    *,
    data_dir: str | Path,
    model_path: str | Path,
    output_dir: str | Path,
    split: str = "test",
    pass_threshold: float | None = None,
    reject_threshold: float | None = None,
) -> tuple[dict, list[dict]]:
    if not records:
        raise ValueError("no frames to evaluate")
    model, metadata = TinyCNN.load(model_path)
    pass_t = (
        float(pass_threshold)
        if pass_threshold is not None
        else float(metadata.get("pass_threshold", 0.35))
    )
    reject_t = (
        float(reject_threshold)
        if reject_threshold is not None
        else float(metadata.get("reject_threshold", 0.65))
    )
    input_size = int(metadata["input_size"])
    mean = float(metadata["mean"])
    std = float(metadata["std"])

    # Warm up lazy allocations without counting them in frame latency.
    first = read_image(records[0].resolve(data_dir))
    warm = preprocess_image(first, input_size, mean=mean, std=std)
    model.predict_proba(warm)

    outcomes: list[str] = []
    latencies: list[float] = []
    predictions: list[dict] = []
    for record in records:
        image = read_image(record.resolve(data_dir))
        start = time.perf_counter()
        tensor = preprocess_image(image, input_size, mean=mean, std=std)
        score = float(model.predict_proba(tensor)[0])
        decision = decide(score, pass_t, reject_t)
        latency_ms = (time.perf_counter() - start) * 1000.0
        outcomes.append(decision.outcome)
        latencies.append(latency_ms)
        predictions.append(
            {
                "frame_id": record.frame_id,
                "item_id": record.item_id,
                "label": record.label,
                "lighting": record.lighting,
                "score": score,
                "outcome": decision.outcome,
                "latency_ms": latency_ms,
            }
        )

    report = evaluate_frames(
        records,
        outcomes,
        latencies,
        metadata={
            "model_path": str(model_path),
            "split": split,
            "pass_threshold": pass_t,
            "reject_threshold": reject_t,
            "frames": len(records),
        },
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        output_dir / "eval_report.json",
        json.dumps(
            {"report": report, "predictions": predictions},
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    atomic_write_text(output_dir / "eval_report.md", report_markdown(report))
    return report, predictions
