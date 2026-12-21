import pytest

from factory_vision.inspector import InspectorEvent, InspectorStore


def _event() -> InspectorEvent:
    return InspectorEvent.create(
        frame_id="frame-1",
        frame_path="inspector/frames/frame-1.png",
        item_id="item-1",
        lighting="dim",
        score=0.5,
        pass_threshold=0.3,
        reject_threshold=0.7,
    )


def test_inspector_queue_and_decision(tmp_path):
    store = InspectorStore(tmp_path)
    event = _event()
    store.enqueue(event)
    store.enqueue(event)  # idempotent
    assert [e.event_id for e in store.pending()] == [event.event_id]

    decision = store.record_decision(event.event_id, "defective", note="scratch", inspector="sam")
    assert decision.label == "defective"
    assert store.pending() == []
    assert store.stats()["defective"] == 1
    with pytest.raises(ValueError):
        store.record_decision(event.event_id, "good")
