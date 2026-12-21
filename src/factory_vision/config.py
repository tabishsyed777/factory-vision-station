from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import yaml


@dataclass
class StationConfig:
    data_dir: Path = Path("data")
    model_path: Path = Path("models/tiny_cnn.npz")
    input_size: int = 64
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    display: bool = True
    lighting: str = "auto"
    uncertain_dir: str = "inspector/frames"
    save_rejects: bool = False


@dataclass
class DecisionConfig:
    pass_threshold: float = 0.35
    reject_threshold: float = 0.65


@dataclass
class TrainingConfig:
    epochs: int = 35
    batch_size: int = 8
    learning_rate: float = 0.004
    weight_decay: float = 0.0001
    pos_weight: float | str = "auto"
    patience: int = 12
    seed: int = 42
    augment: bool = True


@dataclass
class SplitConfig:
    test_fraction: float = 0.20
    val_fraction: float = 0.20
    seed: int = 42


@dataclass
class CalibrationConfig:
    missed_defect_cost: float = 4.0
    false_reject_cost: float = 2.0
    uncertain_cost: float = 0.30
    min_band: float = 0.10


@dataclass
class Config:
    station: StationConfig = field(default_factory=StationConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    source_path: Path | None = None

    def with_data_dir(self, data_dir: str | Path) -> Config:
        return replace(self, station=replace(self.station, data_dir=Path(data_dir)))

    def with_model_path(self, model_path: str | Path) -> Config:
        return replace(self, station=replace(self.station, model_path=Path(model_path)))

    def to_dict(self) -> dict:
        return {
            "station": {
                "data_dir": str(self.station.data_dir),
                "model_path": str(self.station.model_path),
                "input_size": self.station.input_size,
                "camera_index": self.station.camera_index,
                "camera_width": self.station.camera_width,
                "camera_height": self.station.camera_height,
                "display": self.station.display,
                "lighting": self.station.lighting,
                "uncertain_dir": self.station.uncertain_dir,
                "save_rejects": self.station.save_rejects,
            },
            "decision": {
                "pass_threshold": self.decision.pass_threshold,
                "reject_threshold": self.decision.reject_threshold,
            },
            "training": {
                "epochs": self.training.epochs,
                "batch_size": self.training.batch_size,
                "learning_rate": self.training.learning_rate,
                "weight_decay": self.training.weight_decay,
                "pos_weight": self.training.pos_weight,
                "patience": self.training.patience,
                "seed": self.training.seed,
                "augment": self.training.augment,
            },
            "split": {
                "test_fraction": self.split.test_fraction,
                "val_fraction": self.split.val_fraction,
                "seed": self.split.seed,
            },
            "calibration": {
                "missed_defect_cost": self.calibration.missed_defect_cost,
                "false_reject_cost": self.calibration.false_reject_cost,
                "uncertain_cost": self.calibration.uncertain_cost,
                "min_band": self.calibration.min_band,
            },
        }


def _section(raw: dict, name: str) -> dict:
    value = raw.get(name, {})
    return value if isinstance(value, dict) else {}


def _path(value: object, base_dir: Path, default: Path) -> Path:
    if value is None:
        return default
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (base_dir / p).resolve()


def load_config(path: str | Path | None = None) -> Config:
    """Load a YAML config, merging it over the built-in defaults."""
    config_path: Path | None = Path(path).expanduser() if path else None
    if config_path is None:
        candidate = Path("configs/station.yaml")
        config_path = candidate if candidate.exists() else None

    cfg = Config()
    if config_path is None:
        return cfg

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"{config_path}: expected a YAML mapping")
    base = config_path.resolve().parent

    s = _section(raw, "station")
    d = _section(raw, "decision")
    t = _section(raw, "training")
    sp = _section(raw, "split")
    cal = _section(raw, "calibration")

    cfg.station.data_dir = _path(s.get("data_dir"), base, Path("data"))
    cfg.station.model_path = _path(s.get("model_path"), base, Path("models/tiny_cnn.npz"))
    cfg.station.input_size = int(s.get("input_size", cfg.station.input_size))
    cfg.station.camera_index = int(s.get("camera_index", cfg.station.camera_index))
    cfg.station.camera_width = int(s.get("camera_width", cfg.station.camera_width))
    cfg.station.camera_height = int(s.get("camera_height", cfg.station.camera_height))
    cfg.station.display = bool(s.get("display", cfg.station.display))
    cfg.station.lighting = str(s.get("lighting", cfg.station.lighting))
    cfg.station.uncertain_dir = str(s.get("uncertain_dir", cfg.station.uncertain_dir))
    cfg.station.save_rejects = bool(s.get("save_rejects", cfg.station.save_rejects))

    cfg.decision.pass_threshold = float(d.get("pass_threshold", cfg.decision.pass_threshold))
    cfg.decision.reject_threshold = float(d.get("reject_threshold", cfg.decision.reject_threshold))

    cfg.training.epochs = int(t.get("epochs", cfg.training.epochs))
    cfg.training.batch_size = int(t.get("batch_size", cfg.training.batch_size))
    cfg.training.learning_rate = float(t.get("learning_rate", cfg.training.learning_rate))
    cfg.training.weight_decay = float(t.get("weight_decay", cfg.training.weight_decay))
    cfg.training.pos_weight = t.get("pos_weight", cfg.training.pos_weight)
    cfg.training.patience = int(t.get("patience", cfg.training.patience))
    cfg.training.seed = int(t.get("seed", cfg.training.seed))
    cfg.training.augment = bool(t.get("augment", cfg.training.augment))

    cfg.split.test_fraction = float(sp.get("test_fraction", cfg.split.test_fraction))
    cfg.split.val_fraction = float(sp.get("val_fraction", cfg.split.val_fraction))
    cfg.split.seed = int(sp.get("seed", cfg.split.seed))

    cfg.calibration.missed_defect_cost = float(
        cal.get("missed_defect_cost", cfg.calibration.missed_defect_cost)
    )
    cfg.calibration.false_reject_cost = float(
        cal.get("false_reject_cost", cfg.calibration.false_reject_cost)
    )
    cfg.calibration.uncertain_cost = float(
        cal.get("uncertain_cost", cfg.calibration.uncertain_cost)
    )
    cfg.calibration.min_band = float(cal.get("min_band", cfg.calibration.min_band))
    cfg.source_path = config_path.resolve()
    return cfg


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(*paths: str | Path) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


@contextmanager
def file_lock(lock_path: str | Path) -> Iterator[None]:
    """Advisory inter-process lock. No-op on platforms without fcntl."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as handle:
        try:
            import fcntl
        except ImportError:  # pragma: no cover - Windows
            yield
            return
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
