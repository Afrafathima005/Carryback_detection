"""
Point cloud creation from masked depth maps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d


@dataclass
class CameraIntrinsics:
    """Simple pinhole camera intrinsics."""

    fx: float
    fy: float
    cx: float
    cy: float


def default_intrinsics(width: int, height: int) -> CameraIntrinsics:
    """
    Approximate intrinsics for monocular reconstruction.
    Replace this with calibrated camera intrinsics for production.
    """
    focal = max(width, height) * 1.2
    return CameraIntrinsics(fx=focal, fy=focal, cx=width / 2.0, cy=height / 2.0)


def masked_depth_to_pointcloud(
    image_rgb: np.ndarray,
    depth_map: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics | None = None,
    depth_scale: float = 5.0,
    min_depth: float = 0.01,
) -> o3d.geometry.PointCloud:
    """
    Convert masked depth values to an Open3D point cloud.

    depth_scale controls relative z-range for monocular depth.
    """
    h, w = depth_map.shape[:2]
    if intrinsics is None:
        intrinsics = default_intrinsics(w, h)

    valid = (mask > 0) & np.isfinite(depth_map) & (depth_map > min_depth)
    ys, xs = np.where(valid)
    if xs.size == 0:
        return o3d.geometry.PointCloud()

    z = (depth_map[ys, xs].astype(np.float32) * depth_scale) + min_depth
    x = ((xs.astype(np.float32) - intrinsics.cx) * z) / intrinsics.fx
    y = ((ys.astype(np.float32) - intrinsics.cy) * z) / intrinsics.fy

    points = np.stack([x, -y, z], axis=1)
    colors = image_rgb[ys, xs].astype(np.float32) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def clean_pointcloud(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float = 0.01,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> o3d.geometry.PointCloud:
    """Downsample and remove outliers."""
    if len(pcd.points) == 0:
        return pcd
    pcd = pcd.voxel_down_sample(voxel_size=max(voxel_size, 1e-4))
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    return pcd

