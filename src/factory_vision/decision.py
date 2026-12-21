from __future__ import annotations

from dataclasses import dataclass

OUTCOMES = ("pass", "reject", "uncertain")


@dataclass(frozen=True)
class Decision:
    outcome: str
    score: float
    pass_threshold: float
    reject_threshold: float


def decide(
    score: float,
    pass_threshold: float = 0.35,
    reject_threshold: float = 0.65,
) -> Decision:
    """Map P(defective) to Pass / Reject / Uncertain.

    Pass means the frame looks good, Reject means a visible defect, and
    Uncertain means a human should look at it.
    """
    if not 0.0 <= pass_threshold < reject_threshold <= 1.0:
        raise ValueError("require 0 <= pass_threshold < reject_threshold <= 1")
    if not 0.0 <= score <= 1.0:
        raise ValueError("score must be in [0, 1]")
    if score <= pass_threshold:
        outcome = "pass"
    elif score >= reject_threshold:
        outcome = "reject"
    else:
        outcome = "uncertain"
    return Decision(
        outcome=outcome,
        score=float(score),
        pass_threshold=float(pass_threshold),
        reject_threshold=float(reject_threshold),
    )
