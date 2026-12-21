from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np

from .dataset import FrameRecord


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


@dataclass
class ConditionMetrics:
    condition: str
    frames: int
    good_frames: int
    defective_frames: int
    true_pass: int
    false_reject: int
    missed_defect: int
    true_reject: int
    uncertain: int
    uncertain_good: int
    uncertain_defective: int
    missed_defect_rate: float
    missed_defect_ci: tuple[float, float]
    false_reject_rate: float
    false_reject_ci: tuple[float, float]
    uncertain_rate: float
    uncertain_ci: tuple[float, float]
    defective_not_rejected_rate: float
    latency_ms_mean: float
    latency_ms_p50: float
    latency_ms_p95: float
    latency_ms_max: float
    fps: float

    def to_dict(self) -> dict:
        data = asdict(self)
        data["missed_defect_ci"] = list(self.missed_defect_ci)
        data["false_reject_ci"] = list(self.false_reject_ci)
        data["uncertain_ci"] = list(self.uncertain_ci)
        return data


def _condition_metrics(
    condition: str,
    records: Sequence[FrameRecord],
    outcomes: np.ndarray,
    latencies_ms: np.ndarray,
) -> ConditionMetrics:
    labels = np.asarray([record.label for record in records])
    good = labels == "good"
    defective = labels == "defective"
    n = len(records)
    good_n = int(good.sum())
    defect_n = int(defective.sum())

    true_pass = int(np.sum(good & (outcomes == "pass")))
    false_reject = int(np.sum(good & (outcomes == "reject")))
    uncertain_good = int(np.sum(good & (outcomes == "uncertain")))
    true_reject = int(np.sum(defective & (outcomes == "reject")))
    missed = int(np.sum(defective & (outcomes == "pass")))
    uncertain_defect = int(np.sum(defective & (outcomes == "uncertain")))
    uncertain = int(np.sum(outcomes == "uncertain"))

    missed_rate = missed / defect_n if defect_n else 0.0
    false_reject_rate = false_reject / good_n if good_n else 0.0
    uncertain_rate = uncertain / n if n else 0.0
    not_rejected = (missed + uncertain_defect) / defect_n if defect_n else 0.0

    lat = np.asarray(latencies_ms, dtype=np.float64)
    mean = float(lat.mean()) if len(lat) else 0.0
    return ConditionMetrics(
        condition=condition,
        frames=n,
        good_frames=good_n,
        defective_frames=defect_n,
        true_pass=true_pass,
        false_reject=false_reject,
        missed_defect=missed,
        true_reject=true_reject,
        uncertain=uncertain,
        uncertain_good=uncertain_good,
        uncertain_defective=uncertain_defect,
        missed_defect_rate=missed_rate,
        missed_defect_ci=wilson_interval(missed, defect_n),
        false_reject_rate=false_reject_rate,
        false_reject_ci=wilson_interval(false_reject, good_n),
        uncertain_rate=uncertain_rate,
        uncertain_ci=wilson_interval(uncertain, n),
        defective_not_rejected_rate=not_rejected,
        latency_ms_mean=mean,
        latency_ms_p50=float(np.percentile(lat, 50)) if len(lat) else 0.0,
        latency_ms_p95=float(np.percentile(lat, 95)) if len(lat) else 0.0,
        latency_ms_max=float(lat.max()) if len(lat) else 0.0,
        fps=1000.0 / mean if mean > 0 else 0.0,
    )


def evaluate_frames(
    records: Sequence[FrameRecord],
    outcomes: Sequence[str],
    latencies_ms: Sequence[float],
    *,
    required_conditions: Sequence[str] = ("bright", "dim", "side"),
    metadata: dict | None = None,
) -> dict:
    if not (len(records) == len(outcomes) == len(latencies_ms)):
        raise ValueError("records, outcomes and latencies must have the same length")
    outcome_arr = np.asarray(outcomes)
    latency_arr = np.asarray(latencies_ms, dtype=np.float64)
    conditions = sorted({record.lighting for record in records})
    rows: dict[str, dict] = {}
    for condition in conditions:
        indices = [i for i, record in enumerate(records) if record.lighting == condition]
        subset = [records[i] for i in indices]
        rows[condition] = _condition_metrics(
            condition, subset, outcome_arr[indices], latency_arr[indices]
        ).to_dict()
    overall = _condition_metrics("overall", records, outcome_arr, latency_arr).to_dict()
    missing = [condition for condition in required_conditions if condition not in rows]
    return {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "metadata": metadata or {},
        "conditions": rows,
        "overall": overall,
        "missing_required_conditions": missing,
    }


def format_pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def report_markdown(report: dict) -> str:
    meta = report.get("metadata", {})
    lines = [
        "# Factory Vision Station - evaluation report",
        "",
        f"Generated: {report.get('generated_at', '')}",
        "",
    ]
    if meta:
        if "pass_threshold" in meta:
            lines.append(
                f"Decision thresholds: Pass <= **{meta['pass_threshold']:.2f}**, "
                f"Reject >= **{meta['reject_threshold']:.2f}**, otherwise Uncertain."
            )
        if "model_path" in meta:
            lines.append(f"Model: `{meta['model_path']}`")
        if "split" in meta:
            lines.append(f"Split: `{meta['split']}`")
        lines.append("")
    lines.extend(
        [
            "| Lighting | Frames | Good | Defective | Missed defects | False rejects | Uncertain | Latency mean | p95 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, row in list(report["conditions"].items()) + [("overall", report["overall"])]:
        lines.append(
            "| {name} | {frames} | {good} | {defective} | {missed} ({missed_pct}) | "
            "{false_reject} ({false_pct}) | {uncertain} ({unc_pct}) | {mean:.1f} ms | {p95:.1f} ms |".format(
                name=name,
                frames=row["frames"],
                good=row["good_frames"],
                defective=row["defective_frames"],
                missed=row["missed_defect"],
                missed_pct=format_pct(row["missed_defect_rate"]),
                false_reject=row["false_reject"],
                false_pct=format_pct(row["false_reject_rate"]),
                uncertain=row["uncertain"],
                unc_pct=format_pct(row["uncertain_rate"]),
                mean=row["latency_ms_mean"],
                p95=row["latency_ms_p95"],
            )
        )
    lines.extend(
        [
            "",
            (
                "**Definitions.** A *missed defect* is a defective frame shown as Pass. "
                "A *false reject* is a good frame shown as Reject. *Uncertain* is neither; "
                "it goes to the inspector. Latency covers preprocessing, model inference and "
                "the decision, measured per frame after model load."
            ),
        ]
    )
    if report.get("missing_required_conditions"):
        lines.extend(
            [
                "",
                "> Missing required lighting conditions: "
                + ", ".join(report["missing_required_conditions"]),
            ]
        )
    return "\n".join(lines) + "\n"
