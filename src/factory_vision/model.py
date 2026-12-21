from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import CalibrationConfig, TrainingConfig, utc_now
from .dataset import FrameRecord, load_training_arrays

MODEL_FORMAT = "factory-vision-tinycnn-v1"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _im2col(x: np.ndarray, kh: int, kw: int, pad: int) -> np.ndarray:
    n, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(2, 3))
    # (N, C, H, W, kh, kw) -> (N*H*W, C*kh*kw)
    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * w, c * kh * kw)
    return cols


def _col2im(cols: np.ndarray, shape: tuple[int, int, int, int], kh: int, kw: int, pad: int) -> np.ndarray:
    n, c, h, w = shape
    cols_r = cols.reshape(n, h, w, c, kh, kw).transpose(0, 3, 1, 2, 4, 5)
    dx_pad = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dtype=cols.dtype)
    for i in range(kh):
        for j in range(kw):
            dx_pad[:, :, i : i + h, j : j + w] += cols_r[:, :, :, :, i, j]
    return dx_pad[:, :, pad : pad + h, pad : pad + w]


def _maxpool(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, c, h, w = x.shape
    if h % 2 or w % 2:
        raise ValueError("maxpool input dimensions must be even")
    xr = x.reshape(n, c, h // 2, 2, w // 2, 2)
    out = xr.max(axis=(3, 5))
    mask = xr == out[:, :, :, None, :, None]
    return out, mask


def _maxpool_backward(dout: np.ndarray, mask: np.ndarray) -> np.ndarray:
    dxr = mask * dout[:, :, :, None, :, None]
    n, c, h2, _, w2, _ = dxr.shape
    return dxr.reshape(n, c, h2 * 2, w2 * 2)


class TinyCNN:
    """A ~55k parameter CNN implemented in NumPy for edge devices.

    Input is grayscale 64x64 by default. Three convolution/pool stages feed a
    small dense head. It is deliberately tiny: no framework runtime is needed
    on the Raspberry Pi, only NumPy and OpenCV for capture/preprocessing.
    """

    def __init__(
        self,
        input_size: int = 64,
        conv_channels: tuple[int, int, int] = (8, 16, 24),
        hidden: int = 32,
        seed: int = 0,
    ):
        if input_size % 4:
            raise ValueError("input_size must be divisible by 4")
        self.input_size = input_size
        self.conv_channels = tuple(conv_channels)
        self.hidden = hidden
        # Two pooling stages preserve small scratches; the third conv stays at
        # full feature-map resolution before the dense head.
        feature_dim = conv_channels[-1] * (input_size // 4) ** 2
        rng = np.random.default_rng(seed)

        def he(shape: tuple[int, ...]) -> np.ndarray:
            if len(shape) == 4:  # conv: (out, in, kh, kw)
                fan_in = int(np.prod(shape[1:]))
            else:  # dense: (out, in)
                fan_in = shape[1]
            return (rng.normal(0.0, np.sqrt(2.0 / max(fan_in, 1)), shape)).astype(np.float32)

        c1, c2, c3 = conv_channels
        self.params: dict[str, np.ndarray] = {
            "w1": he((c1, 1, 3, 3)),
            "b1": np.zeros(c1, dtype=np.float32),
            "w2": he((c2, c1, 3, 3)),
            "b2": np.zeros(c2, dtype=np.float32),
            "w3": he((c3, c2, 3, 3)),
            "b3": np.zeros(c3, dtype=np.float32),
            "w4": he((hidden, feature_dim)),
            "b4": np.zeros(hidden, dtype=np.float32),
            "w5": he((1, hidden)),
            "b5": np.zeros(1, dtype=np.float32),
        }

    # -- layers ---------------------------------------------------------
    def _conv_forward(
        self, x: np.ndarray, weight: np.ndarray, bias: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n, _, h, w = x.shape
        out_c, _in_c, kh, kw = weight.shape
        cols = _im2col(x, kh, kw, 1)
        out = cols @ weight.reshape(out_c, -1).T + bias
        out = out.reshape(n, h, w, out_c).transpose(0, 3, 1, 2)
        return out, cols

    @staticmethod
    def _conv_backward(
        dout: np.ndarray,
        cols: np.ndarray,
        weight: np.ndarray,
        input_shape: tuple[int, int, int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        out_c, _, kh, kw = weight.shape
        dout_flat = dout.transpose(0, 2, 3, 1).reshape(-1, out_c)
        db = dout_flat.sum(axis=0)
        dw = (cols.T @ dout_flat).T.reshape(weight.shape)
        dcols = dout_flat @ weight.reshape(out_c, -1)
        dx = _col2im(dcols, input_shape, kh, kw, 1)
        return dx, dw, db

    # -- inference ------------------------------------------------------
    def forward(self, x: np.ndarray, *, cache: bool = False):
        if x.ndim == 3:
            x = x[None, ...]
        p = self.params
        c1, cols1 = self._conv_forward(x, p["w1"], p["b1"])
        r1 = np.maximum(c1, 0.0)
        p1, mask1 = _maxpool(r1)
        c2, cols2 = self._conv_forward(p1, p["w2"], p["b2"])
        r2 = np.maximum(c2, 0.0)
        p2, mask2 = _maxpool(r2)
        c3, cols3 = self._conv_forward(p2, p["w3"], p["b3"])
        r3 = np.maximum(c3, 0.0)
        p3 = r3
        flat = p3.reshape(p3.shape[0], -1)
        h_pre = flat @ p["w4"].T + p["b4"]
        h = np.maximum(h_pre, 0.0)
        logits = (h @ p["w5"].T + p["b5"])[:, 0]
        if not cache:
            return logits
        return logits, {
            "x": x,
            "cols1": cols1,
            "c1": c1,
            "mask1": mask1,
            "p1": p1,
            "cols2": cols2,
            "c2": c2,
            "mask2": mask2,
            "p2": p2,
            "cols3": cols3,
            "c3": c3,
            "p3": p3,
            "flat": flat,
            "h_pre": h_pre,
            "h": h,
        }

    def predict_proba(self, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
        if images.ndim == 3:
            images = images[None, ...]
        probs: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            logits = self.forward(images[start : start + batch_size])
            probs.append(_sigmoid(logits))
        return np.concatenate(probs) if probs else np.empty(0, dtype=np.float32)

    def count_parameters(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    # -- training -------------------------------------------------------
    def backward(
        self,
        cache: dict,
        y: np.ndarray,
        *,
        pos_weight: float = 1.0,
    ) -> dict[str, np.ndarray]:
        p = self.params
        h = cache["h"]
        flat = cache["flat"]
        logits = h @ p["w5"].T + p["b5"]
        logits = logits[:, 0]
        n = len(y)
        dz = (
            _sigmoid(logits) * (1.0 + (pos_weight - 1.0) * y) - pos_weight * y
        )[:, None] / n

        grads: dict[str, np.ndarray] = {}
        grads["w5"] = dz.T @ h
        grads["b5"] = dz.sum(axis=0)
        dh = dz @ p["w5"]
        dh_pre = dh * (cache["h_pre"] > 0)
        grads["w4"] = dh_pre.T @ flat
        grads["b4"] = dh_pre.sum(axis=0)
        dflat = dh_pre @ p["w4"]
        dp3 = dflat.reshape(cache["p3"].shape)
        dc3 = dp3 * (cache["c3"] > 0)
        dp2, grads["w3"], grads["b3"] = self._conv_backward(
            dc3, cache["cols3"], p["w3"], cache["p2"].shape
        )
        dr2 = _maxpool_backward(dp2, cache["mask2"])
        dc2 = dr2 * (cache["c2"] > 0)
        dp1, grads["w2"], grads["b2"] = self._conv_backward(
            dc2, cache["cols2"], p["w2"], cache["p1"].shape
        )
        dr1 = _maxpool_backward(dp1, cache["mask1"])
        dc1 = dr1 * (cache["c1"] > 0)
        _, grads["w1"], grads["b1"] = self._conv_backward(
            dc1, cache["cols1"], p["w1"], cache["x"].shape
        )
        return grads

    # -- persistence ----------------------------------------------------
    def save(self, path: str | Path, metadata: dict) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(metadata)
        meta.update(
            {
                "format": MODEL_FORMAT,
                "input_size": self.input_size,
                "conv_channels": list(self.conv_channels),
                "hidden": self.hidden,
                "parameters": self.count_parameters(),
                "saved_at": utc_now(),
            }
        )
        np.savez_compressed(
            path,
            **self.params,
            metadata=np.asarray(json.dumps(meta, sort_keys=True)),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> tuple[TinyCNN, dict]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"model not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"].item()))
            model = cls(
                input_size=int(metadata["input_size"]),
                conv_channels=tuple(metadata["conv_channels"]),
                hidden=int(metadata["hidden"]),
            )
            for key in model.params:
                model.params[key] = np.asarray(data[key], dtype=np.float32)
        return model, metadata


class _Adam:
    def __init__(self, params: dict[str, np.ndarray], lr: float, weight_decay: float):
        self.lr = lr
        self.weight_decay = weight_decay
        self.m = {key: np.zeros_like(value) for key, value in params.items()}
        self.v = {key: np.zeros_like(value) for key, value in params.items()}
        self.t = 0
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for key, grad in grads.items():
            if key.startswith("w"):
                grad = grad + self.weight_decay * params[key]
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (grad * grad)
            m_hat = self.m[key] / (1 - self.beta1**self.t)
            v_hat = self.v[key] / (1 - self.beta2**self.t)
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def _augment_tensor(batch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = batch.copy()
    flip_h = rng.random(len(out)) < 0.5
    out[flip_h] = out[flip_h, :, :, ::-1]
    flip_v = rng.random(len(out)) < 0.2
    out[flip_v] = out[flip_v, :, ::-1, :]
    gain = rng.uniform(0.9, 1.1, size=(len(out), 1, 1, 1)).astype(np.float32)
    bias = rng.uniform(-0.08, 0.08, size=(len(out), 1, 1, 1)).astype(np.float32)
    out = out * gain + bias
    noise = rng.normal(0.0, 0.02, out.shape).astype(np.float32)
    return (out + noise).astype(np.float32)


def roc_auc(y: np.ndarray, scores: np.ndarray) -> float | None:
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    greater = (pos[:, None] > neg[None, :]).mean()
    equal = (pos[:, None] == neg[None, :]).mean()
    return float(greater + 0.5 * equal)


def calibrate_thresholds(
    y: np.ndarray,
    scores: np.ndarray,
    config: CalibrationConfig,
) -> dict:
    """Pick pass/reject thresholds on validation data using an explicit cost."""
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {
            "pass_threshold": 0.35,
            "reject_threshold": 0.65,
            "source": "fallback-defaults",
            "val_missed_defect_rate": None,
            "val_false_reject_rate": None,
            "val_uncertain_rate": None,
        }

    grid = np.round(np.arange(0.05, 0.96, 0.02), 2)
    best: tuple[float, float, float] | None = None
    best_metrics: dict | None = None
    for low in grid:
        for high in grid:
            if high - low < config.min_band:
                continue
            outcome = np.where(scores >= high, "reject", np.where(scores <= low, "pass", "uncertain"))
            good = y == 0
            defective = y == 1
            false_reject = np.mean(outcome[good] == "reject") if good.any() else 0.0
            missed = np.mean(outcome[defective] == "pass") if defective.any() else 0.0
            uncertain = np.mean(outcome == "uncertain")
            cost = (
                config.false_reject_cost * false_reject
                + config.missed_defect_cost * missed
                + config.uncertain_cost * uncertain
            )
            if best is None or cost < best[0] - 1e-12:
                best = (cost, float(low), float(high))
                best_metrics = {
                    "pass_threshold": float(low),
                    "reject_threshold": float(high),
                    "source": "validation-cost-grid",
                    "val_cost": float(cost),
                    "val_missed_defect_rate": float(missed),
                    "val_false_reject_rate": float(false_reject),
                    "val_uncertain_rate": float(uncertain),
                }
    assert best is not None and best_metrics is not None
    return best_metrics


@dataclass
class TrainResult:
    model: TinyCNN
    metadata: dict
    history: list[dict]
    model_path: Path


def train_tiny_cnn(
    train_records: Sequence[FrameRecord],
    val_records: Sequence[FrameRecord],
    *,
    data_dir: str | Path,
    output_path: str | Path,
    training: TrainingConfig,
    calibration: CalibrationConfig,
    progress: Callable[[str], None] = print,
) -> TrainResult:
    if not train_records:
        raise ValueError("no training records")
    if not val_records:
        raise ValueError("no validation records; run split or provide val items")

    input_size = 64
    mean, std = _dataset_stats(train_records, data_dir, input_size)
    x_train, y_train, _, _ = load_training_arrays(
        train_records, data_dir, input_size=input_size, mean=mean, std=std
    )
    x_val, y_val, _, _ = load_training_arrays(
        val_records, data_dir, input_size=input_size, mean=mean, std=std
    )

    n_pos = float(y_train.sum())
    n_neg = float(len(y_train) - n_pos)
    if training.pos_weight == "auto":
        pos_weight = float(np.clip(n_neg / max(n_pos, 1.0), 0.5, 5.0))
    else:
        pos_weight = float(training.pos_weight)

    rng = np.random.default_rng(training.seed)
    model = TinyCNN(input_size=input_size, seed=training.seed)
    optimizer = _Adam(model.params, training.learning_rate, training.weight_decay)
    best_auc = -1.0
    best_loss = float("inf")
    best_params = {key: value.copy() for key, value in model.params.items()}
    best_epoch = 0
    stale = 0
    history: list[dict] = []

    progress(
        f"training on {len(y_train)} frames ({int(n_pos)} defective) / "
        f"validating on {len(y_val)} frames; params={model.count_parameters()}"
    )
    for epoch in range(1, training.epochs + 1):
        order = rng.permutation(len(x_train))
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(order), training.batch_size):
            idx = order[start : start + training.batch_size]
            batch = x_train[idx]
            if training.augment:
                batch = _augment_tensor(batch, rng)
            yb = y_train[idx]
            logits, cache = model.forward(batch, cache=True)
            loss = np.mean(
                pos_weight * yb * _softplus(-logits) + (1.0 - yb) * _softplus(logits)
            )
            grads = model.backward(cache, yb, pos_weight=pos_weight)
            optimizer.step(model.params, grads)
            epoch_loss += float(loss)
            batches += 1

        val_logits = model.forward(x_val)
        val_loss = float(
            np.mean(pos_weight * y_val * _softplus(-val_logits) + (1.0 - y_val) * _softplus(val_logits))
        )
        val_probs = _sigmoid(val_logits)
        auc = roc_auc(y_val, val_probs)
        auc = float("nan") if auc is None else auc
        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss / max(batches, 1),
                "val_loss": val_loss,
                "val_auc": auc,
            }
        )
        progress(
            f"epoch {epoch:02d}/{training.epochs}: train={epoch_loss / max(batches, 1):.4f} "
            f"val={val_loss:.4f} auc={auc:.3f}"
        )

        score = auc if not np.isnan(auc) else -val_loss
        if score > best_auc + 1e-6:
            best_auc = score
            best_loss = val_loss
            best_params = {key: value.copy() for key, value in model.params.items()}
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= training.patience:
                progress(f"early stop at epoch {epoch} (best epoch {best_epoch})")
                break

    model.params = best_params
    val_probs = model.predict_proba(x_val)
    calibration_result = calibrate_thresholds(y_val, val_probs, calibration)
    final_auc = roc_auc(y_val, val_probs)
    metadata = {
        "model": "TinyCNN",
        "classes": ["good", "defective"],
        "positive_class": "defective",
        "input_size": input_size,
        "mean": mean,
        "std": std,
        "use_clahe": True,
        "pos_weight": pos_weight,
        "epochs_requested": training.epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "val_auc": final_auc,
        "calibration": calibration_result,
        "pass_threshold": calibration_result["pass_threshold"],
        "reject_threshold": calibration_result["reject_threshold"],
        "history": history,
        "n_train": len(y_train),
        "n_val": len(y_val),
        "train_items": sorted({r.item_id for r in train_records}),
        "val_items": sorted({r.item_id for r in val_records}),
        "trained_at": utc_now(),
    }
    output_path = Path(output_path)
    model.save(output_path, metadata)
    progress(
        f"thresholds: pass<={metadata['pass_threshold']:.2f} "
        f"reject>={metadata['reject_threshold']:.2f} (uncertain in between)"
    )
    progress(f"saved model: {output_path}")
    return TrainResult(model=model, metadata=metadata, history=history, model_path=output_path)


def _dataset_stats(
    records: Sequence[FrameRecord], data_dir: str | Path, input_size: int
) -> tuple[float, float]:
    from .imaging import dataset_mean_std, read_image

    images = [read_image(record.resolve(data_dir)) for record in records]
    return dataset_mean_std(images, input_size)
