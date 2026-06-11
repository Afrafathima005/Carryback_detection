"""
Relative volume estimation from carry-back-only 3D geometry.
"""

from __future__ import annotations

import numpy as np
import open3d as o3d


def estimate_relative_volume(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float | None = None,
) -> float:
    """
    Estimate relative volume using voxel occupancy.

    Output is in relative cubic units for monocular depth.
    When LiDAR depth is integrated later, this can become metric volume.
    """
    if len(pcd.points) == 0:
        return 0.0

    points = np.asarray(pcd.points)
    if points.shape[0] < 10:
        return 0.0

    if voxel_size is None:
        distances = pcd.compute_nearest_neighbor_distance()
        mean_dist = float(np.mean(distances)) if distances else 0.01
        voxel_size = max(mean_dist * 1.5, 0.005)

    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=voxel_size)
    num_voxels = len(voxel_grid.get_voxels())
    return float(num_voxels * (voxel_size ** 3))

