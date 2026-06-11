"""
Mesh generation utilities for carry-back-only digital twin.
"""

from __future__ import annotations

import numpy as np
import open3d as o3d


def _estimate_alpha(pcd: o3d.geometry.PointCloud) -> float:
    if len(pcd.points) < 20:
        return 0.02
    distances = pcd.compute_nearest_neighbor_distance()
    avg_dist = float(np.mean(distances)) if distances else 0.01
    return max(avg_dist * 2.0, 0.005)


def generate_mesh(pcd: o3d.geometry.PointCloud) -> o3d.geometry.TriangleMesh | None:
    """
    Reconstruct a surface from the carry-back point cloud.
    Returns None when the point cloud is too sparse.
    """
    if len(pcd.points) < 50:
        return None

    pcd.estimate_normals()
    alpha = _estimate_alpha(pcd)

    try:
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
        mesh.compute_vertex_normals()
        return mesh
    except Exception:
        pass

    try:
        mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=7)
        mesh.compute_vertex_normals()
        return mesh
    except Exception:
        return None

