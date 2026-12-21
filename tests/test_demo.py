from __future__ import annotations

from factory_vision.demo import build_demo


def test_demo_end_to_end(tmp_path):
    result = build_demo(
        tmp_path / "demo",
        items_per_class=3,
        variants=1,
        epochs=1,
        progress=lambda _msg: None,
    )
    assert (tmp_path / "demo" / "artifacts" / "eval" / "eval_report.md").exists()
    assert "conditions" in result["report"]
