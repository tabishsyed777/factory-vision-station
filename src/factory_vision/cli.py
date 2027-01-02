from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import __version__
from .camera import OpenCVCameraSource, SyntheticProductSource
from .config import Config, load_config
from .dataset import assert_group_isolation, Manifest, add_frame, manifest_summary, records_for_split, split_records
from .evaluation import evaluate_model
from .imaging import estimate_lighting
from .inspector import InspectorStore
from .model import train_tiny_cnn
from .retraining import apply_inspector_decisions
from .station import Station


def _config(args: argparse.Namespace) -> Config:
    cfg = load_config(args.config)
    if args.data_dir:
        cfg = cfg.with_data_dir(args.data_dir)
    if args.model_path:
        cfg = cfg.with_model_path(args.model_path)
    return cfg


def _manifest(cfg: Config) -> Manifest:
    return Manifest(cfg.station.data_dir)


def _collect(args: argparse.Namespace, cfg: Config) -> int:
    manifest = _manifest(cfg)
    source = None
    if args.source in {"auto", "camera"}:
        try:
            source = OpenCVCameraSource(args.camera_index, cfg.station.camera_width, cfg.station.camera_height)
            print(f"capturing from camera {args.camera_index}")
        except RuntimeError as exc:
            if args.source == "camera":
                raise
            print(f"camera unavailable ({exc}); using synthetic source")
    if source is None:
        source = SyntheticProductSource(
            label=args.label,
            lighting=args.lighting if args.lighting != "auto" else "normal",
            item_id=args.item_id,
        )
        print("capturing synthetic frames")
    count = 0
    try:
        for _ in range(args.count):
            frame = source.read()
            if frame is None:
                break
            lighting = estimate_lighting(frame) if args.lighting == "auto" else args.lighting
            record = add_frame(
                manifest,
                frame,
                item_id=args.item_id,
                label=args.label,
                lighting=lighting,
                source=args.source,
                notes=args.notes,
            )
            count += 1
            print(f"  {record.frame_id} -> {record.path} ({lighting})")
            if args.interval > 0:
                time.sleep(args.interval)
    finally:
        source.close()
    print(f"saved {count} frames to {manifest.data_dir}")
    return 0 if count else 1


def _split(args: argparse.Namespace, cfg: Config) -> int:
    manifest = _manifest(cfg)
    records = manifest.load()
    if not records:
        raise SystemExit("no frames in manifest; run collect first")
    if args.resplit:
        records = split_records(
            records,
            test_fraction=args.test_fraction,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )
    else:
        assigned = [record for record in records if record.split != "unassigned"]
        item_split = {record.item_id: record.split for record in assigned}
        fresh = []
        for record in records:
            if record.split != "unassigned":
                continue
            if record.item_id in item_split:
                fresh.append(replace(record, split=item_split[record.item_id]))
            else:
                fresh.append(record)
        new_groups = [record for record in fresh if record.split == "unassigned"]
        kept = [record for record in fresh if record.split != "unassigned"]
        if not new_groups:
            manifest.save([*assigned, *kept])
            print("no unassigned items; use --resplit to regroup everything")
        else:
            split_new = split_records(
                new_groups,
                test_fraction=args.test_fraction,
                val_fraction=args.val_fraction,
                seed=args.seed,
            )
            records = [*assigned, *kept, *split_new]
            manifest.save(records)
    print(manifest_summary(records))
    return 0


def _train(args: argparse.Namespace, cfg: Config) -> int:
    manifest = _manifest(cfg)
    if args.with_inspector:
        summary = apply_inspector_decisions(manifest, InspectorStore(cfg.station.data_dir))
        print(f"inspector decisions applied: {summary or 'nothing to apply'}")
    records = manifest.load()
    assert_group_isolation(records)
    train_records = records_for_split(records, "train")
    val_records = records_for_split(records, "val")
    training = replace(
        cfg.training,
        epochs=args.epochs if args.epochs is not None else cfg.training.epochs,
        augment=not args.no_augment,
    )
    train_tiny_cnn(
        train_records,
        val_records,
        data_dir=cfg.station.data_dir,
        output_path=cfg.station.model_path,
        training=training,
        calibration=cfg.calibration,
    )
    return 0


def _eval(args: argparse.Namespace, cfg: Config) -> int:
    manifest = _manifest(cfg)
    all_records = manifest.load()
    assert_group_isolation(all_records)
    records = records_for_split(all_records, args.split)
    if not records:
        raise SystemExit(f"no frames in split {args.split!r}")
    report, _ = evaluate_model(
        records,
        data_dir=cfg.station.data_dir,
        model_path=cfg.station.model_path,
        output_dir=args.output,
        split=args.split,
        pass_threshold=args.pass_threshold,
        reject_threshold=args.reject_threshold,
    )
    print(report["overall"])
    print(f"wrote {Path(args.output) / 'eval_report.md'}")
    return 0


def _run(args: argparse.Namespace, cfg: Config) -> int:
    source = None
    if args.source in {"auto", "camera"}:
        try:
            source = OpenCVCameraSource(args.camera_index, cfg.station.camera_width, cfg.station.camera_height)
        except RuntimeError as exc:
            if args.source == "camera":
                raise
            print(f"camera unavailable ({exc}); using synthetic source")
    if source is None:
        source = SyntheticProductSource(
            label=args.label,
            lighting=args.lighting if args.lighting != "auto" else "normal",
            item_id=args.item_id,
        )
    station = Station(
        config=cfg,
        display=not args.headless,
        lighting=args.lighting,
        item_id=args.item_id,
        pass_threshold=args.pass_threshold,
        reject_threshold=args.reject_threshold,
        save_uncertain=not args.no_save_uncertain,
    )

    def show(result) -> None:
        extra = f" saved={result.saved_path}" if result.saved_path else ""
        print(
            f"{result.outcome.upper():9s} p={result.score:.3f} "
            f"{result.latency_ms:6.1f} ms light={result.lighting}{extra}"
        )

    results = station.run(source, max_frames=args.max_frames, on_result=show)
    counts: dict[str, int] = {}
    for result in results:
        counts[result.outcome] = counts.get(result.outcome, 0) + 1
    print(f"processed {len(results)} frames: {counts}")
    return 0


def _inspect(args: argparse.Namespace, cfg: Config) -> int:
    app = Path(__file__).with_name("inspector_app.py")
    env = os.environ.copy()
    env["FVS_DATA_DIR"] = str(cfg.station.data_dir)
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        "--server.port",
        str(args.port),
        "--server.headless",
        "true" if args.headless else "false",
    ]
    return subprocess.call(cmd, env=env)


def _apply(args: argparse.Namespace, cfg: Config) -> int:
    summary = apply_inspector_decisions(_manifest(cfg), InspectorStore(cfg.station.data_dir))
    print(summary or "nothing to apply")
    return 0


def _relabel(args: argparse.Namespace, cfg: Config) -> int:
    record = _manifest(cfg).update(args.frame_id, label=args.label)
    print(record)
    return 0


def _summary(args: argparse.Namespace, cfg: Config) -> int:
    records = _manifest(cfg).load()
    print(f"data_dir: {cfg.station.data_dir}")
    print(manifest_summary(records))
    print(InspectorStore(cfg.station.data_dir).stats())
    return 0


def _doctor(args: argparse.Namespace, cfg: Config) -> int:
    import cv2

    print(f"factory-vision {__version__}")
    print(f"python {sys.version.split()[0]}")
    print(f"numpy {np.__version__}")
    print(f"opencv {cv2.__version__}")
    print(f"data_dir: {cfg.station.data_dir}")
    print(f"model: {cfg.station.model_path} ({'found' if Path(cfg.station.model_path).exists() else 'missing'})")
    records = _manifest(cfg).load()
    print(f"manifest frames: {len(records)}")
    if records:
        print(manifest_summary(records))
    print(InspectorStore(cfg.station.data_dir).stats())
    try:
        import streamlit  # noqa: F401

        print("inspector UI: streamlit available")
    except ImportError:
        print("inspector UI: streamlit MISSING (pip install '.[ui]')")
    return 0


def _demo(args: argparse.Namespace, cfg: Config) -> int:
    from .demo import build_demo

    result = build_demo(
        args.dir,
        items_per_class=args.items_per_class,
        variants=args.variants,
        epochs=args.epochs,
        force=args.force,
    )
    print(f"demo directory: {result['directory']}")
    print(f"model: {result['model_path']}")
    print(f"report: {result['eval_markdown']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="factory-vision",
        description="Offline camera station for visible product defects.",
    )
    parser.add_argument("--config", help="YAML config path (default: configs/station.yaml if present)")
    parser.add_argument("--data-dir", help="override station data directory")
    parser.add_argument("--model-path", help="override model path")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("collect", help="capture and label good/defective frames")
    p.add_argument("--item-id", required=True)
    p.add_argument("--label", choices=("good", "defective"), required=True)
    p.add_argument("--lighting", choices=("auto", "normal", "bright", "dim", "side"), default="auto")
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--source", choices=("auto", "camera", "synthetic"), default="auto")
    p.add_argument("--camera-index", type=int, default=0)
    p.add_argument("--interval", type=float, default=0.0, help="seconds between frames")
    p.add_argument("--notes", default="")
    p.set_defaults(func=_collect)

    p = sub.add_parser("split", help="group-split frames by item ID")
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--resplit",
        action="store_true",
        help="regroup every frame (default: keep existing splits, assign only new items)",
    )
    p.set_defaults(func=_split)

    p = sub.add_parser("train", help="train the TinyCNN")
    p.add_argument("--epochs", type=int)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument(
        "--with-inspector",
        action="store_true",
        help="fold inspector decisions into the manifest first",
    )
    p.set_defaults(func=_train)

    p = sub.add_parser("eval", help="evaluate a split and write per-lighting metrics")
    p.add_argument("--split", default="test", choices=("train", "val", "test"))
    p.add_argument("--output", default="artifacts/eval")
    p.add_argument("--pass-threshold", type=float)
    p.add_argument("--reject-threshold", type=float)
    p.set_defaults(func=_eval)

    p = sub.add_parser("run", help="run the live camera station")
    p.add_argument("--source", choices=("auto", "camera", "synthetic"), default="auto")
    p.add_argument("--camera-index", type=int, default=0)
    p.add_argument("--lighting", choices=("auto", "normal", "bright", "dim", "side"), default="auto")
    p.add_argument("--item-id", default="live")
    p.add_argument("--label", choices=("good", "defective"), default="defective", help="synthetic source only")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--no-save-uncertain", action="store_true")
    p.add_argument("--pass-threshold", type=float)
    p.add_argument("--reject-threshold", type=float)
    p.set_defaults(func=_run)

    p = sub.add_parser("inspect", help="open the Streamlit inspector screen")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--headless", action="store_true")
    p.set_defaults(func=_inspect)

    p = sub.add_parser("apply-decisions", help="fold inspector decisions into the manifest")
    p.set_defaults(func=_apply)

    p = sub.add_parser("relabel", help="change a frame label")
    p.add_argument("--frame-id", required=True)
    p.add_argument("--label", choices=("good", "defective"), required=True)
    p.set_defaults(func=_relabel)

    p = sub.add_parser("summary", help="show manifest and inspector counts")
    p.set_defaults(func=_summary)

    p = sub.add_parser("doctor", help="check the local installation")
    p.set_defaults(func=_doctor)

    p = sub.add_parser("demo", help="generate a synthetic dataset, train and evaluate")
    p.add_argument("--dir", default="data/demo")
    p.add_argument("--items-per-class", type=int, default=20)
    p.add_argument("--variants", type=int, default=2)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = _config(args)
    return int(args.func(args, cfg) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
