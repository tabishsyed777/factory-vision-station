import pytest

from factory_vision.decision import decide


def test_decision_bands():
    assert decide(0.10, 0.35, 0.65).outcome == "pass"
    assert decide(0.35, 0.35, 0.65).outcome == "pass"
    assert decide(0.50, 0.35, 0.65).outcome == "uncertain"
    assert decide(0.65, 0.35, 0.65).outcome == "reject"
    assert decide(0.90, 0.35, 0.65).outcome == "reject"


@pytest.mark.parametrize(
    "score,low,high",
    [(0.5, 0.6, 0.4), (-0.1, 0.2, 0.8), (1.1, 0.2, 0.8)],
)
def test_decision_rejects_invalid_inputs(score, low, high):
    with pytest.raises(ValueError):
        decide(score, low, high)
