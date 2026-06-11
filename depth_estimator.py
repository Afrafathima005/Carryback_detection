"""
Depth estimation module with pluggable depth sources.

Current source:
- Monocular Depth Anything V2 (preferred)
- MiDaS fallback

Future:
- Replace with LiDAR depth provider without changing the pipeline interface.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch


@dataclass
class DepthOutput:
    """Depth output as normalized relative depth in [0, 1]."""

    depth_map: np.ndarray
    source_name: str


class DepthProvider:
    """Abstract depth source interface for digital twin compatibility."""

    def estimate(self, image_bgr: np.ndarray) -> DepthOutput:
        raise NotImplementedError


class ExternalDepthProvider(DepthProvider):
    """
    Provider for externally supplied depth maps (LiDAR-ready interface).

    The map can be metric depth from LiDAR or relative depth from any source.
    It is normalized into [0, 1] for this MVP pipeline.
    """

    def __init__(self, depth_map: np.ndarray, source_name: str = "External depth") -> None:
        if depth_map.ndim != 2:
            raise ValueError("External depth map must be a single-channel (HxW) array.")
        self.depth_map = self._normalize_depth(depth_map)
        self.source_name = source_name

    @staticmethod
    def _normalize_depth(depth: np.ndarray) -> np.ndarray:
        depth = depth.astype(np.float32)
        valid = np.isfinite(depth)
        if not np.any(valid):
            return np.zeros_like(depth, dtype=np.float32)
        d_min = float(np.min(depth[valid]))
        d_max = float(np.max(depth[valid]))
        if d_max - d_min < 1e-6:
            return np.zeros_like(depth, dtype=np.float32)
        return (depth - d_min) / (d_max - d_min + 1e-8)

    def estimate(self, image_bgr: np.ndarray) -> DepthOutput:
        h, w = image_bgr.shape[:2]
        depth = self.depth_map
        if depth.shape != (h, w):
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        return DepthOutput(depth_map=depth, source_name=self.source_name)


class MonocularDepthProvider(DepthProvider):
    """Depth Anything V2 with MiDaS fallback."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.backend = None
        self.source_name = ""
        self._load_backend()

    def _load_backend(self) -> None:
        # Preferred backend: Depth Anything V2 (transformers).
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            model_id = "depth-anything/Depth-Anything-V2-Small-hf"
            self.image_processor = AutoImageProcessor.from_pretrained(model_id)
            self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device)
            self.model.eval()
            self.backend = "depth_anything_v2"
            self.source_name = "Depth Anything V2"
            return
        except Exception:
            pass

        # Fallback backend: MiDaS.
        try:
            self.midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")
            self.midas.to(self.device).eval()
            transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
            self.midas_transform = transforms.dpt_transform
            self.backend = "midas"
            self.source_name = "MiDaS (fallback)"
            return
        except Exception as exc:
            raise RuntimeError(
                "Could not load Depth Anything V2 or MiDaS. "
                "Install dependencies and ensure internet access for first-time model download."
            ) from exc

    @staticmethod
    def _normalize_depth(depth: np.ndarray) -> np.ndarray:
        depth = depth.astype(np.float32)
        valid = np.isfinite(depth)
        if not np.any(valid):
            return np.zeros_like(depth, dtype=np.float32)

        d_min = float(np.min(depth[valid]))
        d_max = float(np.max(depth[valid]))
        if d_max - d_min < 1e-6:
            return np.zeros_like(depth, dtype=np.float32)
        return (depth - d_min) / (d_max - d_min + 1e-8)

    def estimate(self, image_bgr: np.ndarray) -> DepthOutput:
        h, w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        if self.backend == "depth_anything_v2":
            from PIL import Image

            pil_img = Image.fromarray(image_rgb)
            inputs = self.image_processor(images=pil_img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
                pred_depth = outputs.predicted_depth
                pred_depth = torch.nn.functional.interpolate(
                    pred_depth.unsqueeze(1),
                    size=(h, w),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
            depth = pred_depth.detach().cpu().numpy()
            depth = self._normalize_depth(depth)
            return DepthOutput(depth_map=depth, source_name=self.source_name)

        if self.backend == "midas":
            input_batch = self.midas_transform(image_rgb).to(self.device)
            with torch.no_grad():
                prediction = self.midas(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=(h, w),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
            depth = prediction.detach().cpu().numpy()
            depth = self._normalize_depth(depth)
            return DepthOutput(depth_map=depth, source_name=self.source_name)

        raise RuntimeError("No depth backend initialized.")

