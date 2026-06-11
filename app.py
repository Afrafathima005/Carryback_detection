"""
Digital Twin MVP for carry-back-only reconstruction from a single image.

Run:
    streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import streamlit as st
import streamlit.components.v1 as components

from twin_builder import build_bed_plan_preview
from mesh_generator import generate_mesh
from pointcloud import clean_pointcloud, masked_depth_to_pointcloud
from segmentation import CarryBackSegmenter
from volume_estimator import estimate_relative_volume
from depth_estimator import MonocularDepthProvider, ExternalDepthProvider
from viewer import (
    build_mask_preview,
    build_threejs_twin_html,
    depth_to_colormap,
    mesh_to_figure,
    pointcloud_to_figure,
)


# Bump _SEGMENTER_CACHE_VERSION when segmentation.py API changes (clears stale cache).
_SEGMENTER_CACHE_VERSION = 4


@st.cache_resource(show_spinner=False)
def get_segmenter(_cache_version: int = _SEGMENTER_CACHE_VERSION) -> CarryBackSegmenter:
    del _cache_version  # only used to invalidate Streamlit cache after code updates
    return CarryBackSegmenter()


@st.cache_resource(show_spinner=False)
def get_depth_provider() -> MonocularDepthProvider:
    return MonocularDepthProvider()


def _read_uploaded_image(uploaded_file) -> np.ndarray:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Could not decode uploaded image.")
    return image_bgr


def _read_uploaded_depth(uploaded_file) -> np.ndarray:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    depth_raw = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise ValueError("Could not decode uploaded depth map.")
    if depth_raw.ndim == 3:
        depth_raw = cv2.cvtColor(depth_raw, cv2.COLOR_BGR2GRAY)
    return depth_raw.astype(np.float32)


def main() -> None:
    st.set_page_config(page_title="Carry-Back Digital Twin MVP", layout="wide")
    st.title("Carry-Back Digital Twin MVP")
    st.caption("Segmentation -> Depth -> Carry-back-only 3D Twin -> Relative Volume")

    with st.sidebar:
        st.header("Settings")
        conf = st.slider("Segmentation confidence", 0.05, 0.90, 0.35, 0.05)
        restrict_bed = st.checkbox("Restrict mask to truck bed region", value=True)
        include_walls = st.checkbox("Include wall carry-back (floor + walls)", value=True)
        depth_source = st.selectbox(
            "Depth source",
            ["Monocular (Depth Anything/MiDaS)", "External depth map (LiDAR-ready)"],
        )
        depth_scale = st.slider("Depth scale (relative)", 1.0, 20.0, 5.0, 0.5)
        voxel_size = st.slider("Point cloud voxel size", 0.002, 0.05, 0.01, 0.001)
        show_mesh = st.checkbox("Show mesh reconstruction", value=True)
        enable_threejs = st.checkbox("Show Three.js haul truck twin", value=True)
        truck_model_url = st.text_input(
            "Caterpillar/haul truck .glb URL (optional)",
            value="",
            help="Paste a public direct URL to a GLB model for realistic truck rendering.",
        )
        save_outputs = st.checkbox("Save outputs to runs/digital_twin", value=True)

    uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp"])
    if uploaded is None:
        st.info("Upload one haul truck image to build the carry-back digital twin.")
        return

    image_bgr = _read_uploaded_image(uploaded)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    depth_uploaded = None
    if depth_source == "External depth map (LiDAR-ready)":
        st.info("Upload aligned depth map (same scene, same viewpoint).")
        depth_uploaded = st.file_uploader(
            "Upload depth map",
            type=["png", "tif", "tiff", "jpg", "jpeg", "bmp", "npy"],
        )
        if depth_uploaded is None:
            st.warning("Depth source is set to external; upload a depth map to continue.")
            return

    if st.button("Build Digital Twin", type="primary"):
        with st.spinner("Loading models and running digital twin pipeline..."):
            segmenter = get_segmenter()
            if depth_source == "Monocular (Depth Anything/MiDaS)":
                depth_provider = get_depth_provider()
            else:
                if depth_uploaded.name.lower().endswith(".npy"):
                    depth_map_external = np.load(depth_uploaded)
                else:
                    depth_map_external = _read_uploaded_depth(depth_uploaded)
                depth_provider = ExternalDepthProvider(
                    depth_map=depth_map_external,
                    source_name="External depth map (LiDAR-ready)",
                )

            seg = segmenter.predict(
                image_bgr=image_bgr,
                conf=conf,
                restrict_to_bed=restrict_bed,
                include_walls=include_walls,
            )
            depth = depth_provider.estimate(image_bgr=image_bgr)

            masked_depth = depth.depth_map.copy()
            masked_depth[seg.carryback_mask == 0] = 0.0

            pcd = masked_depth_to_pointcloud(
                image_rgb=image_rgb,
                depth_map=masked_depth,
                mask=seg.carryback_mask,
                depth_scale=depth_scale,
            )
            pcd = clean_pointcloud(pcd, voxel_size=voxel_size)
            mesh = generate_mesh(pcd) if show_mesh else None

            volume = estimate_relative_volume(pcd)

        st.success("Digital Twin generated.")
        st.metric("Carry-back confidence", f"{seg.confidence:.2%}")
        st.metric("Estimated relative volume", f"{volume:.6f} unit^3")
        st.caption(
            f"Depth source: {depth.source_name}. "
            "Pipeline is modular: you can swap monocular depth with LiDAR depth without changing downstream reconstruction."
        )

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original image")
            st.image(image_rgb, use_container_width=True)
        with col2:
            st.subheader("Segmentation mask (carry-back only)")
            st.image(
                build_mask_preview(image_bgr, seg.carryback_mask, seg.bed_roi, seg.bed_regions),
                use_container_width=True,
            )
            st.caption(
                "Green = bed ROI. Blue = floor carry-back. Purple = wall carry-back."
            )

        col3, col4 = st.columns(2)
        with col3:
            st.subheader("Depth map")
            st.image(depth_to_colormap(depth.depth_map), use_container_width=True)
        with col4:
            st.subheader("Masked carry-back depth")
            st.image(
                depth_to_colormap(depth.depth_map, mask=seg.carryback_mask),
                use_container_width=True,
            )

        st.subheader("Interactive 3D Digital Twin")
        mesh_fig = mesh_to_figure(mesh)
        if mesh_fig is not None:
            st.plotly_chart(mesh_fig, use_container_width=True)
        else:
            st.plotly_chart(pointcloud_to_figure(pcd), use_container_width=True)

        if enable_threejs:
            st.subheader("Realistic Three.js Haul Truck View")
            plan_col, twin_col = st.columns(2)
            with plan_col:
                st.caption("Bed plan (same layout as 3D twin)")
                st.image(
                    build_bed_plan_preview(image_rgb, seg.carryback_mask, include_walls=include_walls),
                    use_container_width=True,
                )
            with twin_col:
                threejs_html = build_threejs_twin_html(
                    image_rgb=image_rgb,
                    mask=seg.carryback_mask,
                    masked_depth=masked_depth,
                    include_walls=include_walls,
                    model_url=truck_model_url,
                )
                components.html(threejs_html, height=680, scrolling=False)
            st.caption(
                "3D twin shows floor mound + wall textures when wall carry-back is enabled."
            )

        if save_outputs:
            out_dir = Path("runs") / "digital_twin" / datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / "original.jpg"), image_bgr)
            cv2.imwrite(str(out_dir / "annotated.jpg"), seg.annotated_bgr)
            cv2.imwrite(str(out_dir / "mask.png"), (seg.carryback_mask * 255).astype(np.uint8))
            cv2.imwrite(str(out_dir / "depth.png"), (np.clip(depth.depth_map, 0, 1) * 255).astype(np.uint8))
            cv2.imwrite(
                str(out_dir / "masked_depth.png"),
                (np.clip(masked_depth, 0, 1) * 255).astype(np.uint8),
            )
            o3d.io.write_point_cloud(str(out_dir / "carryback_points.ply"), pcd)
            if mesh is not None:
                o3d.io.write_triangle_mesh(str(out_dir / "carryback_mesh.ply"), mesh)
            (out_dir / "volume.txt").write_text(
                f"estimated_relative_volume={volume:.8f}\n"
                f"confidence={seg.confidence:.6f}\n"
                f"depth_source={depth.source_name}\n",
                encoding="utf-8",
            )
            st.info(f"Saved artifacts to: {out_dir}")

        with st.expander("Pipeline notes"):
            st.write(
                "- Only carry-back mask pixels are passed to depth masking and 3D reconstruction.\n"
                "- Background and truck bed regions are excluded from point cloud generation.\n"
                "- Relative volume is computed from voxel occupancy.\n"
                "- LiDAR-ready mode is supported via external depth map input while preserving the same pipeline."
            )


if __name__ == "__main__":
    main()

