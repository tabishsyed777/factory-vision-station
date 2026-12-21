from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from .config import Config
from .dataset import Manifest, add_frame, manifest_summary, records_for_split, split_records
from .evaluation import evaluate_model
from .model import train_tiny_cnn
from .synth import generate_product_image

DEMO_LIGHTING = ("bright", "dim", "side")


def build_demo(
    directory: str | Path,
    *,
    items_per_class: int = 20,
    variants: int = 2,
    epochs: int = 45,
    force: bool = False,
    progress: Callable[[str], None] = print,
) -> dict:
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        if not force:
            raise FileExistsError(f"{directory} is not empty; pass --force to replace it")
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(directory)

    progress(
        f"generating {items_per_class * 2} synthetic items x {len(DEMO_LIGHTING)} lighting "
        f"x {variants} variants"
    )
    for label in ("good", "defective"):
        for index in range(items_per_class):
            item_id = f"demo-{label}-{index:02d}"
            for variant in range(variants):
                for lighting in DEMO_LIGHTING:
                    image = generate_product_image(
                        item_id, label, lighting, variant=variant
                    )
                    add_frame(
                        manifest,
                        image,
                        item_id=item_id,
                        label=label,
                        lighting=lighting,
                        source="synthetic",
                        notes=f"demo variant={variant}",
                    )

    records = manifest.load()
    records = split_records(
        records, test_fraction=0.2, val_fraction=0.2, seed=42
    )
    manifest.save(records)
    summary = manifest_summary(records)
    progress(f"manifest split: {summary}")

    config = Config()
    config = config.with_data_dir(directory)
    config = config.with_model_path(directory / "models" / "tiny_cnn.npz")
    train_records = records_for_split(records, "train")
    val_records = records_for_split(records, "val")
    test_records = records_for_split(records, "test")

    result = train_tiny_cnn(
        train_records,
        val_records,
        data_dir=directory,
        output_path=config.station.model_path,
        training=replace(config.training, epochs=epochs, patience=7),
        calibration=config.calibration,
        progress=progress,
    )
    report, _ = evaluate_model(
        test_records,
        data_dir=directory,
        model_path=config.station.model_path,
        output_dir=directory / "artifacts" / "eval",
        split="test",
    )
    progress(
        f"test: missed defects {report['overall']['missed_defect_rate']:.1%}, "
        f"false rejects {report['overall']['false_reject_rate']:.1%}, "
        f"uncertain {report['overall']['uncertain_rate']:.1%}, "
        f"latency {report['overall']['latency_ms_mean']:.1f} ms"
    )
    return {
        "directory": str(directory),
        "model_path": str(result.model_path),
        "eval_json": str(directory / "artifacts" / "eval" / "eval_report.json"),
        "eval_markdown": str(directory / "artifacts" / "eval" / "eval_report.md"),
        "report": report,
    }
