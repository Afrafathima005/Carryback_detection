"""
Train a YOLOv11 instance segmentation model for mining haul truck carry-back.

Usage:
    python train.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from ultralytics import YOLO

from utils import (
    BEST_MODEL_PATH,
    DATA_YAML,
    PRETRAINED_WEIGHTS,
    TRAIN_BEST_WEIGHTS,
    TRAIN_RUN_NAME,
    copy_best_weights_to_models,
    ensure_directories,
)


def validate_dataset_config() -> None:
    """Stop early with a clear message if data.yaml or folders are missing."""
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset config not found: {DATA_YAML}")

    # Ultralytics resolves train/val paths relative to data.yaml location
    project_root = DATA_YAML.parent
    train_images = project_root / "train" / "images"
    val_images = project_root / "valid" / "images"

    if not train_images.is_dir():
        raise FileNotFoundError(
            f"Training images folder not found: {train_images}\n"
            "Expected: train/images and train/labels next to data.yaml"
        )

    if not val_images.is_dir():
        raise FileNotFoundError(
            f"Validation images folder not found: {val_images}\n"
            "Expected: valid/images and valid/labels next to data.yaml"
        )


def print_training_metrics(trainer) -> None:
    """Print key metrics after training completes."""
    metrics = trainer.metrics
    if not metrics:
        print("\nTraining finished. See runs/segment/ for plots and logs.")
        return

    print("\n" + "=" * 60)
    print("TRAINING METRICS (validation)")
    print("=" * 60)

    # Segmentation metrics (names may vary slightly by Ultralytics version)
    metric_labels = [
        ("Box mAP50", "metrics/mAP50(B)"),
        ("Box mAP50-95", "metrics/mAP50-95(B)"),
        ("Mask mAP50", "metrics/mAP50(M)"),
        ("Mask mAP50-95", "metrics/mAP50-95(M)"),
        ("Precision (B)", "metrics/precision(B)"),
        ("Recall (B)", "metrics/recall(B)"),
    ]

    for label, key in metric_labels:
        value = metrics.get(key)
        if value is not None:
            print(f"  {label}: {float(value):.4f}")

    print("=" * 60)


def main() -> int:
    """Run YOLOv11 segmentation training and save best.pt to models/."""
    try:
        ensure_directories()
        validate_dataset_config()

        print("=" * 60)
        print("Carry-Back Segmentation Training (YOLOv11)")
        print("=" * 60)
        print(f"  Pretrained: {PRETRAINED_WEIGHTS}")
        print(f"  Dataset:    {DATA_YAML}")
        print(f"  Epochs:     50")
        print(f"  Image size: 640")
        print("=" * 60)

        # Load official YOLOv11 nano segmentation weights (downloads on first run)
        model = YOLO(PRETRAINED_WEIGHTS)

        # Train; Ultralytics automatically keeps the best checkpoint by val metric
        results = model.train(
            data=str(DATA_YAML),
            epochs=50,
            imgsz=640,
            # Do not set project — Ultralytics builds runs/segment/{name}/ automatically
            name=TRAIN_RUN_NAME,
            exist_ok=True,  # overwrite previous run with same name
            save=True,  # save checkpoints including best.pt
            plots=True,  # save training curves
            verbose=True,
            # Augmentation preset for segmentation robustness.
            # This increases per-epoch sample diversity without altering dataset files.
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=7.0,
            translate=0.12,
            scale=0.45,
            shear=2.0,
            perspective=0.0005,
            fliplr=0.5,
            flipud=0.0,  # keep off unless upside-down views are realistic
            mosaic=0.9,
            mixup=0.12,
        )

        # Print metrics from the returned Results object when available
        if hasattr(results, "results_dict") and results.results_dict:
            print("\nFinal results summary:")
            for key, value in results.results_dict.items():
                if isinstance(value, (int, float)):
                    print(f"  {key}: {value:.4f}")

        # Also print from the trainer if accessible
        if hasattr(model, "trainer") and model.trainer is not None:
            print_training_metrics(model.trainer)

        # Copy best weights to models/best.pt for predict.py and webcam.py
        saved_path = copy_best_weights_to_models()
        print(f"\nBest model saved to: {saved_path}")
        print(f"Training weights also at: {TRAIN_BEST_WEIGHTS}")

        return 0

    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[ERROR] Training failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
