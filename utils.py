"""
Shared helpers for carry-back segmentation (paths, model loading, detection logic).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Project paths (all scripts run from the project root folder)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_YAML = PROJECT_ROOT / "data.yaml"
MODELS_DIR = PROJECT_ROOT / "models"
RUNS_DIR = PROJECT_ROOT / "runs"
BEST_MODEL_PATH = MODELS_DIR / "best.pt"
UPLOAD_OUTPUT_DIR = RUNS_DIR / "upload"

# Ultralytics save path: runs/{task}/{project}/{name} → runs/segment/carryback (default project)
TRAIN_RUN_NAME = "carryback"
TRAIN_WEIGHTS_DIR = RUNS_DIR / "segment" / TRAIN_RUN_NAME / "weights"
TRAIN_BEST_WEIGHTS = TRAIN_WEIGHTS_DIR / "best.pt"

# Default pretrained checkpoint for YOLOv11 instance segmentation
PRETRAINED_WEIGHTS = "yolo11n-seg.pt"

# Minimum confidence to count a detection as carry-back
CONF_THRESHOLD = 0.25

# Cached model instance (loaded once for faster repeated inference)
_model: YOLO | None = None


@dataclass
class SegmentationResult:
    """Structured output from a single segmentation run."""

    original_bgr: np.ndarray
    annotated_bgr: np.ndarray
    detected: bool
    confidence: float
    saved_path: Path | None = None

    @property
    def original_rgb(self) -> np.ndarray:
        """Original image in RGB for UI display."""
        return bgr_to_rgb(self.original_bgr)

    @property
    def annotated_rgb(self) -> np.ndarray:
        """Annotated image in RGB for UI display."""
        return bgr_to_rgb(self.annotated_bgr)

    def status_text(self, conf_threshold: float = CONF_THRESHOLD) -> str:
        """Human-readable detection summary."""
        if self.detected:
            return f"Carry-back: DETECTED\nConfidence: {self.confidence:.2%}"
        if self.confidence > 0:
            return (
                f"Carry-back: NOT DETECTED\n"
                f"Confidence: {self.confidence:.2%} (below threshold {conf_threshold})"
            )
        return "Carry-back: NOT DETECTED\nConfidence: 0.00%"


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert OpenCV BGR image to RGB for display libraries."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def load_image_as_bgr(source: Union[str, Path, np.ndarray]) -> np.ndarray:
    """
    Load an image as a BGR numpy array.

    Args:
        source: File path or RGB/BGR numpy array (Gradio uploads are RGB).
    """
    if isinstance(source, (str, Path)):
        image = cv2.imread(str(source))
        if image is None:
            raise ValueError(f"Could not read image: {source}")
        return image

    if isinstance(source, np.ndarray):
        if source.ndim != 3 or source.shape[2] != 3:
            raise ValueError("Image array must be H x W x 3.")
        # Gradio and most UI libraries provide RGB arrays
        return cv2.cvtColor(source, cv2.COLOR_RGB2BGR)

    raise TypeError(f"Unsupported image source type: {type(source)}")


def get_model() -> YOLO:
    """Load and cache the trained YOLO segmentation model."""
    global _model
    if _model is None:
        model_path = resolve_model_path()
        model_instance = YOLO(str(model_path))
        model_instance.fuse()
        _model = model_instance
    return _model


def run_segmentation(
    source: Union[str, Path, np.ndarray],
    conf: float = CONF_THRESHOLD,
    auto_save: bool = True,
    output_path: Path | None = None,
) -> SegmentationResult:
    """
    Run YOLOv11 segmentation on one image.

    Args:
        source: Image path or numpy array.
        conf: Confidence threshold for predictions.
        auto_save: Save annotated image automatically when True.
        output_path: Optional explicit save path (used by predict.py).

    Returns:
        SegmentationResult with original/annotated images and detection info.
    """
    original_bgr = load_image_as_bgr(source)
    model = get_model()

    results = model.predict(
        source=original_bgr,
        conf=conf,
        save=False,
        verbose=False,
    )

    if not results:
        raise RuntimeError("Model returned no results.")

    result = results[0]
    detected, confidence = analyze_result(result, conf_threshold=conf)
    annotated_bgr = result.plot()

    saved_path = None
    if auto_save or output_path is not None:
        UPLOAD_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = UPLOAD_OUTPUT_DIR / f"segmented_{timestamp}.jpg"
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(output_path), annotated_bgr)
        saved_path = output_path

    return SegmentationResult(
        original_bgr=original_bgr,
        annotated_bgr=annotated_bgr,
        detected=detected,
        confidence=confidence,
        saved_path=saved_path,
    )


def ensure_directories() -> None:
    """Create output folders if they do not exist yet."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_trained_best_weights() -> Path | None:
    """
    Locate best.pt under runs/ (handles older runs with duplicated paths).

    Returns:
        Newest best.pt path, or None if not found.
    """
    candidates = list(RUNS_DIR.rglob("weights/best.pt"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def copy_best_weights_to_models() -> Path:
    """
    Copy the best checkpoint from the training run into models/best.pt.

    Returns:
        Path to models/best.pt

    Raises:
        FileNotFoundError: If training has not produced best.pt yet.
    """
    ensure_directories()

    source = TRAIN_BEST_WEIGHTS if TRAIN_BEST_WEIGHTS.is_file() else find_trained_best_weights()

    if source is None or not source.is_file():
        raise FileNotFoundError(
            f"Trained weights not found at: {TRAIN_BEST_WEIGHTS}\n"
            "Run train.py first to train the model."
        )

    shutil.copy2(source, BEST_MODEL_PATH)
    print(f"Copied weights: {source} -> {BEST_MODEL_PATH}")
    return BEST_MODEL_PATH


def resolve_model_path() -> Path:
    """
    Pick which weights file to use for inference (prefer models/best.pt).

    Returns:
        Path to a .pt weights file.

    Raises:
        FileNotFoundError: If no trained model is available.
    """
    if BEST_MODEL_PATH.is_file():
        return BEST_MODEL_PATH

    if TRAIN_BEST_WEIGHTS.is_file():
        return TRAIN_BEST_WEIGHTS

    found = find_trained_best_weights()
    if found is not None:
        return found

    raise FileNotFoundError(
        "No trained model found.\n"
        f"  Expected: {BEST_MODEL_PATH}\n"
        f"  Or:       {TRAIN_BEST_WEIGHTS}\n"
        "Train first: python train.py"
    )


def analyze_result(result, conf_threshold: float = CONF_THRESHOLD) -> tuple[bool, float]:
    """
    Decide whether carry-back was detected and return the top confidence.

    Args:
        result: One Ultralytics Results object from model.predict().
        conf_threshold: Minimum score to treat a mask as a detection.

    Returns:
        (detected, confidence) where confidence is 0.0 if nothing detected.
    """
    boxes = result.boxes

    # No instances predicted on this frame/image
    if boxes is None or len(boxes) == 0:
        return False, 0.0

    confidences = boxes.conf.cpu().numpy()
    max_conf = float(confidences.max())

    detected = max_conf >= conf_threshold
    return detected, max_conf
