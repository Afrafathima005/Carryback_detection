"""
Segmentation module for extracting only carry-back masks using YOLO.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from twin_builder import estimate_bed_roi, split_bed_regions
from utils import CONF_THRESHOLD, resolve_model_path


@dataclass
class SegmentationOutput:
    """Structured output of carry-back segmentation."""

    annotated_bgr: np.ndarray
    carryback_mask: np.ndarray  # uint8 binary mask, shape HxW
    confidence: float
    class_ids: list[int]
    bed_roi: np.ndarray | None = None
    bed_regions: dict[str, np.ndarray] | None = None


class CarryBackSegmenter:
    """Wraps a trained YOLO segmentation model for carry-back extraction."""

    def __init__(self, model_path: Path | None = None) -> None:
        resolved = Path(model_path) if model_path is not None else resolve_model_path()
        self.model = YOLO(str(resolved))
        self.model.fuse()
        self.class_names = {int(k): str(v).lower() for k, v in self.model.names.items()}

    def _is_carryback_class(self, class_id: int) -> bool:
        name = self.class_names.get(int(class_id), "")
        return "carryback" in name or "carry-back" in name

    @staticmethod
    def _refine_mask(mask: np.ndarray, bed_roi: np.ndarray) -> np.ndarray:
        """Clean mask and keep only blobs inside the truck bed region."""
        if mask.dtype != np.uint8:
            mask = mask.astype(np.uint8)
        if not np.any(mask):
            return mask

        mask = cv2.bitwise_and(mask, bed_roi)

        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            return mask

        h, w = mask.shape
        min_area = int(0.004 * h * w)
        clean = np.zeros_like(mask)

        cx_img, cy_img = w / 2.0, h * 0.62
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            cx, cy = centroids[label]
            if not bed_roi[int(cy), int(cx)]:
                continue
            dist = np.hypot(cx - cx_img, cy - cy_img)
            if dist > max(w, h) * 0.40:
                continue
            clean[labels == label] = 1

        if not np.any(clean):
            return mask
        return clean

    def predict(
        self,
        image_bgr: np.ndarray,
        conf: float = CONF_THRESHOLD,
        restrict_to_bed: bool = True,
        include_walls: bool = True,
    ) -> SegmentationOutput:
        """Run model prediction and return a union carry-back mask."""
        results = self.model.predict(source=image_bgr, conf=conf, save=False, verbose=False)
        if not results:
            raise RuntimeError("YOLO returned no segmentation results.")

        result = results[0]
        h, w = image_bgr.shape[:2]
        if restrict_to_bed:
            bed_roi = estimate_bed_roi(h, w, include_walls=include_walls)
            bed_regions = split_bed_regions(bed_roi) if include_walls else None
        else:
            bed_roi = np.ones((h, w), dtype=np.uint8)
            bed_regions = None

        combined_mask = np.zeros((h, w), dtype=np.uint8)
        confidences: list[float] = []
        class_ids: list[int] = []

        if result.masks is not None and result.boxes is not None:
            masks = result.masks.data.cpu().numpy()
            boxes = result.boxes
            box_classes = boxes.cls.cpu().numpy().astype(int)
            box_confs = boxes.conf.cpu().numpy().astype(float)

            for idx, (cls_id, score) in enumerate(zip(box_classes, box_confs)):
                if idx >= len(masks):
                    break
                if not self._is_carryback_class(int(cls_id)):
                    continue

                mask_i = (masks[idx] > 0.5).astype(np.uint8)
                if mask_i.shape != (h, w):
                    mask_i = cv2.resize(mask_i, (w, h), interpolation=cv2.INTER_NEAREST)
                mask_i = cv2.bitwise_and(mask_i, bed_roi)
                combined_mask = np.maximum(combined_mask, mask_i)
                confidences.append(float(score))
                class_ids.append(int(cls_id))

        combined_mask = self._refine_mask(combined_mask, bed_roi)
        confidence = max(confidences) if confidences else 0.0
        annotated = result.plot()

        return SegmentationOutput(
            annotated_bgr=annotated,
            carryback_mask=combined_mask,
            confidence=confidence,
            class_ids=class_ids,
            bed_roi=bed_roi,
            bed_regions=bed_regions,
        )
