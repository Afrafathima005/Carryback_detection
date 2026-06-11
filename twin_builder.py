"""
Build carry-back height-field and wall textures for the Three.js digital twin.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np


def estimate_bed_full_roi(h: int, w: int) -> np.ndarray:
    """Full truck bed ROI: floor + side walls + far wall (excludes sky/mine outside)."""
    roi = np.zeros((h, w), dtype=np.uint8)
    top_y = int(h * 0.18)
    bot_y = int(h * 0.96)
    top_x0, top_x1 = int(w * 0.22), int(w * 0.78)
    bot_x0, bot_x1 = int(w * 0.05), int(w * 0.95)
    pts = np.array(
        [[top_x0, top_y], [top_x1, top_y], [bot_x1, bot_y], [bot_x0, bot_y]],
        dtype=np.int32,
    )
    cv2.fillPoly(roi, [pts], 1)
    return roi


def estimate_bed_floor_roi(h: int, w: int) -> np.ndarray:
    """Bed floor only — excludes far wall / cabin end."""
    roi = np.zeros((h, w), dtype=np.uint8)
    top_y = int(h * 0.40)
    bot_y = int(h * 0.96)
    top_x0, top_x1 = int(w * 0.26), int(w * 0.74)
    bot_x0, bot_x1 = int(w * 0.08), int(w * 0.92)
    pts = np.array(
        [[top_x0, top_y], [top_x1, top_y], [bot_x1, bot_y], [bot_x0, bot_y]],
        dtype=np.int32,
    )
    cv2.fillPoly(roi, [pts], 1)
    return roi


def estimate_bed_roi(h: int, w: int, include_walls: bool = True) -> np.ndarray:
    if include_walls:
        return estimate_bed_full_roi(h, w)
    return estimate_bed_floor_roi(h, w)


def split_bed_regions(bed_full_roi: np.ndarray) -> dict[str, np.ndarray]:
    """Split full bed ROI into floor and wall zones (rear camera view)."""
    h, w = bed_full_roi.shape
    regions = {
        "floor": np.zeros((h, w), dtype=np.uint8),
        "back_wall": np.zeros((h, w), dtype=np.uint8),
        "left_wall": np.zeros((h, w), dtype=np.uint8),
        "right_wall": np.zeros((h, w), dtype=np.uint8),
    }
    ys, xs = np.where(bed_full_roi > 0)
    if xs.size == 0:
        return regions

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    rh = max(y1 - y0, 1)
    rw = max(x1 - x0, 1)

    back_cut = y0 + int(rh * 0.34)
    floor_start = y0 + int(rh * 0.30)

    for y in range(h):
        for x in range(w):
            if not bed_full_roi[y, x]:
                continue
            rel_x = (x - x0) / rw
            if y <= back_cut:
                regions["back_wall"][y, x] = 1
            elif y >= floor_start and 0.14 < rel_x < 0.86:
                regions["floor"][y, x] = 1
            elif rel_x <= 0.18:
                regions["left_wall"][y, x] = 1
            elif rel_x >= 0.82:
                regions["right_wall"][y, x] = 1
            else:
                regions["floor"][y, x] = 1

    return regions


def _bed_roi_bbox(bed_roi: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(bed_roi > 0)
    if xs.size == 0:
        h, w = bed_roi.shape
        return 0, 0, w - 1, h - 1
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _rgba_to_data_url(rgba: np.ndarray) -> str:
    encoded_ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    if not encoded_ok:
        raise RuntimeError("Failed to encode texture.")
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_region_texture_url(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    region: np.ndarray,
    size: tuple[int, int] = (320, 160),
) -> str | None:
    """RGBA texture for one bed surface (carry-back visible, rest transparent)."""
    combined = mask.astype(np.float32) * region.astype(np.float32)
    if not np.any(combined > 0.1):
        return None

    ys, xs = np.where(combined > 0.1)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    crop_rgb = image_rgb[y0 : y1 + 1, x0 : x1 + 1]
    crop_a = np.clip(combined[y0 : y1 + 1, x0 : x1 + 1] * 255, 0, 255).astype(np.uint8)

    crop_rgb = cv2.resize(crop_rgb, size, interpolation=cv2.INTER_LINEAR)
    crop_a = cv2.resize(crop_a, size, interpolation=cv2.INTER_LINEAR)
    rgba = np.dstack([crop_rgb, crop_a])
    return _rgba_to_data_url(rgba)


def build_wall_textures(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    bed_full_roi: np.ndarray,
) -> dict[str, str | None]:
    regions = split_bed_regions(bed_full_roi)
    return {
        "back_wall": build_region_texture_url(image_rgb, mask, regions["back_wall"], (280, 140)),
        "left_wall": build_region_texture_url(image_rgb, mask, regions["left_wall"], (360, 140)),
        "right_wall": build_region_texture_url(image_rgb, mask, regions["right_wall"], (360, 140)),
    }


def build_height_field(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    masked_depth: np.ndarray | None,
    bed_roi: np.ndarray | None = None,
    grid: int = 64,
    max_height: float = 0.65,
) -> dict | None:
    """Height grid for bed floor carry-back."""
    h, w = mask.shape
    if bed_roi is None:
        bed_roi = estimate_bed_floor_roi(h, w)

    floor_mask = mask.astype(np.float32) * bed_roi.astype(np.float32)
    if not np.any(floor_mask > 0.5):
        return None

    x0, y0, x1, y1 = _bed_roi_bbox(bed_roi)
    mask_crop = floor_mask[y0 : y1 + 1, x0 : x1 + 1]
    rgb_crop = image_rgb[y0 : y1 + 1, x0 : x1 + 1]

    if masked_depth is not None and masked_depth.shape == mask.shape:
        depth_crop = masked_depth[y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
        depth_crop[mask_crop < 0.5] = 0.0
        if np.any(depth_crop > 0):
            d_valid = depth_crop[mask_crop > 0.5]
            d_min, d_max = float(d_valid.min()), float(d_valid.max())
            depth_crop = (
                (depth_crop - d_min) / (d_max - d_min + 1e-8)
                if d_max - d_min > 1e-6
                else mask_crop.copy()
            )
        else:
            depth_crop = mask_crop.copy()
    else:
        depth_crop = mask_crop.copy()

    mask_g = cv2.resize(mask_crop, (grid, grid), interpolation=cv2.INTER_LINEAR)
    depth_g = cv2.resize(depth_crop, (grid, grid), interpolation=cv2.INTER_LINEAR)
    rgb_g = cv2.resize(rgb_crop, (grid, grid), interpolation=cv2.INTER_LINEAR)

    depth_g = cv2.GaussianBlur(depth_g, (0, 0), 0.9)
    mask_binary = (np.clip(mask_g, 0, 1) >= 0.25).astype(np.float32)
    heights = depth_g * mask_binary * max_height

    bed_color = np.array([0.56, 0.58, 0.62], dtype=np.float32)
    colors = rgb_g.astype(np.float32) / 255.0
    for r in range(grid):
        for c in range(grid):
            if mask_binary[r, c] < 0.5:
                colors[r, c] = bed_color
                heights[r, c] = 0.0

    heights_flat: list[float] = []
    colors_flat: list[list[float]] = []
    alphas_flat: list[float] = []
    for iy in range(grid):
        for ix in range(grid):
            img_row = grid - 1 - ix
            img_col = grid - 1 - iy
            heights_flat.append(float(heights[img_row, img_col]))
            colors_flat.append(colors[img_row, img_col].tolist())
            alphas_flat.append(float(mask_binary[img_row, img_col]))

    return {
        "grid": grid,
        "heights": heights_flat,
        "colors": colors_flat,
        "alphas": alphas_flat,
        "bbox": [x0, y0, x1, y1],
        "max_height": max_height,
    }


def build_twin_payload(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    masked_depth: np.ndarray | None,
    include_walls: bool = True,
) -> dict:
    h, w = mask.shape
    full_roi = estimate_bed_full_roi(h, w)
    regions = split_bed_regions(full_roi)
    floor_roi = regions["floor"] if include_walls else estimate_bed_floor_roi(h, w)

    payload: dict = {
        "floor": build_height_field(image_rgb, mask, masked_depth, bed_roi=floor_roi),
        "walls": {},
    }
    if include_walls:
        payload["walls"] = build_wall_textures(image_rgb, mask, full_roi)
    return payload


def build_bed_plan_preview(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    include_walls: bool = True,
    grid: int = 64,
) -> np.ndarray:
    """Unfolded bed preview: floor + wall carry-back regions."""
    h, w = mask.shape
    full_roi = estimate_bed_full_roi(h, w)
    regions = split_bed_regions(full_roi)

    floor_roi = regions["floor"] if include_walls else estimate_bed_floor_roi(h, w)
    active = mask.astype(np.float32) * (
        full_roi.astype(np.float32)
        if include_walls
        else floor_roi.astype(np.float32)
    )

    if not np.any(active > 0.5):
        out = np.full((420, 420, 3), 140, dtype=np.uint8)
        cv2.putText(out, "No carry-back detected", (60, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        return out

    preview = image_rgb.copy()
    wall_overlay = np.zeros_like(image_rgb)
    wall_overlay[:, :, 0] = 80
    wall_overlay[:, :, 2] = 255
    floor_overlay = np.zeros_like(image_rgb)
    floor_overlay[:, :, 2] = 255

    wall_zone = (regions["back_wall"] | regions["left_wall"] | regions["right_wall"]).astype(bool)
    floor_zone = regions["floor"].astype(bool)
    m = active > 0.5

    preview[m & wall_zone] = cv2.addWeighted(preview, 0.45, wall_overlay, 0.55, 0)[m & wall_zone]
    preview[m & floor_zone] = cv2.addWeighted(preview, 0.45, floor_overlay, 0.55, 0)[m & floor_zone]

    x0, y0, x1, y1 = _bed_roi_bbox(full_roi if include_walls else floor_roi)
    preview = preview[y0 : y1 + 1, x0 : x1 + 1]
    preview = cv2.resize(preview, (420, 420), interpolation=cv2.INTER_LINEAR)
    cv2.putText(preview, "Blue=floor  Purple=walls", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return preview
