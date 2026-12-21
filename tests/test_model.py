from __future__ import annotations

import numpy as np

from factory_vision.config import CalibrationConfig
from factory_vision.model import TinyCNN, calibrate_thresholds, roc_auc


def test_forward_backward_and_persistence(tmp_path):
    rng = np.random.default_rng(3)
    model = TinyCNN(input_size=16, seed=1)
    x = rng.normal(size=(4, 1, 16, 16)).astype(np.float32)
    y = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    logits, cache = model.forward(x, cache=True)
    assert logits.shape == (4,)
    grads = model.backward(cache, y, pos_weight=1.5)
    assert set(grads) == set(model.params)
    for key, grad in grads.items():
        assert grad.shape == model.params[key].shape
        assert np.isfinite(grad).all()

    path = tmp_path / "model.npz"
    model.save(path, {"mean": 0.5, "std": 0.2, "pass_threshold": 0.3, "reject_threshold": 0.7})
    loaded, metadata = TinyCNN.load(path)
    assert metadata["pass_threshold"] == 0.3
    for key in model.params:
        np.testing.assert_allclose(model.params[key], loaded.params[key], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(model.predict_proba(x), loaded.predict_proba(x), rtol=1e-6)


def test_calibration_returns_ordered_band():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32)
    scores = np.array([0.05, 0.1, 0.2, 0.4, 0.6, 0.7, 0.8, 0.95], dtype=np.float32)
    result = calibrate_thresholds(y, scores, CalibrationConfig(min_band=0.1))
    assert 0 <= result["pass_threshold"] < result["reject_threshold"] <= 1
    assert roc_auc(y, scores) == 1.0
