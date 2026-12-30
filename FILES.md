# File guide

[Back to the README](README.md) · 31 tracked paths, grouped by folder. Generated dependencies and local settings are excluded.

## Root

- [`.gitignore`](.gitignore) — Local artifacts excluded from version control
- [`FILES.md`](FILES.md) — Navigation index for the repository
- [`Makefile`](Makefile) — Shortcuts for local workflows
- [`README.md`](README.md) — Project overview, setup and operating notes
- [`pyproject.toml`](pyproject.toml) — Python packaging, dependencies and tool settings

## configs

- [`station.yaml`](configs/station.yaml) — Project resource for station

## src/factory_vision

- [`__init__.py`](src/factory_vision/__init__.py) — Python package entry point for factory_vision
- [`__main__.py`](src/factory_vision/__main__.py) — Command-line module entry point
- [`camera.py`](src/factory_vision/camera.py) — Camera · FrameSource, OpenCVCameraSource, SyntheticProductSource
- [`cli.py`](src/factory_vision/cli.py) — Cli · build_parser, main
- [`config.py`](src/factory_vision/config.py) — Config · StationConfig, DecisionConfig, TrainingConfig
- [`dataset.py`](src/factory_vision/dataset.py) — Dataset · FrameRecord, Manifest, add_frame
- [`decision.py`](src/factory_vision/decision.py) — Decision · Decision, decide
- [`demo.py`](src/factory_vision/demo.py) — Demo · build_demo
- [`evaluation.py`](src/factory_vision/evaluation.py) — Evaluation · evaluate_model
- [`imaging.py`](src/factory_vision/imaging.py) — Imaging · read_image, save_image, center_crop_square
- [`inspector.py`](src/factory_vision/inspector.py) — Inspector · InspectorEvent, InspectorDecision, InspectorStore
- [`inspector_app.py`](src/factory_vision/inspector_app.py) — Streamlit inspector screen for uncertain frames.
- [`metrics.py`](src/factory_vision/metrics.py) — Metrics · wilson_interval, ConditionMetrics, evaluate_frames
- [`model.py`](src/factory_vision/model.py) — Model · TinyCNN, roc_auc, calibrate_thresholds
- [`retraining.py`](src/factory_vision/retraining.py) — Retraining · apply_inspector_decisions
- [`station.py`](src/factory_vision/station.py) — Station · StationResult, Station
- [`synth.py`](src/factory_vision/synth.py) — Synth · generate_product_image

## tests

- [`conftest.py`](tests/conftest.py) — Conftest
- [`test_dataset.py`](tests/test_dataset.py) — Checks dataset · test_split_is_grouped_by_item, test_manifest_summary_counts
- [`test_decision.py`](tests/test_decision.py) — Checks decision · test_decision_bands, test_decision_rejects_invalid_inputs
- [`test_demo.py`](tests/test_demo.py) — Checks demo · test_demo_end_to_end
- [`test_inspector.py`](tests/test_inspector.py) — Checks inspector · test_inspector_queue_and_decision
- [`test_metrics.py`](tests/test_metrics.py) — Checks metrics · test_per_condition_metrics
- [`test_model.py`](tests/test_model.py) — Checks model · test_forward_backward_and_persistence, test_calibration_returns_ordered_band
- [`test_station_and_retraining.py`](tests/test_station_and_retraining.py) — Checks station and retraining · test_station_routes_uncertain_frame_to_inspector, test_retraining_never_uses_test_items
