from __future__ import annotations

from pathlib import Path

from factory_vision.config import Config
from factory_vision.dataset import FrameRecord, Manifest
from factory_vision.imaging import save_image
from factory_vision.inspector import InspectorEvent, InspectorStore
from factory_vision.retraining import apply_inspector_decisions
from factory_vision.station import Station
from factory_vision.synth import generate_product_image


def _write_model(data_dir: Path, pass_threshold: float, reject_threshold: float):
    from factory_vision.model import TinyCNN

    model = TinyCNN(input_size=16, seed=2)
    model.save(
        data_dir / "models" / "tiny_cnn.npz",
        {
            "mean": 0.5,
            "std": 0.2,
            "pass_threshold": pass_threshold,
            "reject_threshold": reject_threshold,
        },
    )


def test_station_routes_uncertain_frame_to_inspector(tmp_path):
    _write_model(tmp_path, 0.0, 1.0)
    cfg = Config().with_data_dir(tmp_path).with_model_path(tmp_path / "models" / "tiny_cnn.npz")
    station = Station(config=cfg, display=False, lighting="bright")
    frame = generate_product_image("live-item", "defective", "bright", variant=1)
    result = station.process(frame)
    assert result.outcome == "uncertain"
    assert result.saved_path is not None
    assert Path(tmp_path / result.saved_path).exists()
    pending = InspectorStore(tmp_path).pending()
    assert len(pending) == 1
    assert pending[0].event_id == result.event_id


def test_retraining_never_uses_test_items(tmp_path):
    manifest = Manifest(tmp_path)
    manifest.save(
        [
            FrameRecord(
                frame_id="test-frame",
                path="raw/test.png",
                item_id="test-item",
                label="good",
                split="test",
                lighting="bright",
            )
        ]
    )
    store = InspectorStore(tmp_path)
    for item_id in ("test-item", "new-item"):
        rel = f"inspector/frames/{item_id}.png"
        save_image(tmp_path / rel, generate_product_image(item_id, "defective", "bright"))
        event = InspectorEvent.create(
            frame_id=item_id,
            frame_path=rel,
            item_id=item_id,
            lighting="bright",
            score=0.5,
            pass_threshold=0.3,
            reject_threshold=0.7,
        )
        store.enqueue(event)
        store.record_decision(event.event_id, "defective", inspector="sam")

    summary = apply_inspector_decisions(manifest, store)
    assert summary["skipped_test_item"] == 1
    assert summary["added_to_train"] == 1
    records = manifest.load()
    assert any(r.item_id == "new-item" and r.split == "train" for r in records)
    assert not any(r.item_id == "test-item" and r.source == "inspector" for r in records)
