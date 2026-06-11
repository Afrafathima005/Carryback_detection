"""
Premium Flask backend for Carry-Back Digital Twin.
Exposes endpoints for image prediction, runs history, and serves the static Caterpillar frontend.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from flask import Flask, jsonify, request, send_from_directory

# Import existing modules
from segmentation import CarryBackSegmenter
from depth_estimator import MonocularDepthProvider, ExternalDepthProvider
from pointcloud import clean_pointcloud, masked_depth_to_pointcloud
from mesh_generator import generate_mesh
from volume_estimator import estimate_relative_volume
from twin_builder import build_twin_payload
from viewer import build_mask_preview, depth_to_colormap

# Initialize Flask App
app = Flask(__name__, static_folder="static", static_url_path="")

# Cache segmenter and depth provider
segmenter = None
depth_provider_mono = None

def get_segmenter_cached() -> CarryBackSegmenter:
    global segmenter
    if segmenter is None:
        segmenter = CarryBackSegmenter()
    return segmenter

def get_depth_provider_mono_cached() -> MonocularDepthProvider:
    global depth_provider_mono
    if depth_provider_mono is None:
        depth_provider_mono = MonocularDepthProvider()
    return depth_provider_mono

def image_to_base64(image_rgb: np.ndarray, ext: str = ".jpg") -> str:
    """Helper to convert RGB numpy image to base64 data URL."""
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(ext, image_bgr)
    if not ok:
        raise ValueError("Could not encode image to BGR.")
    b64 = base64.b64encode(buffer).decode("utf-8")
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    return f"data:{mime};base64,{b64}"

@app.route("/")
def serve_index():
    return send_from_directory("static", "index.html")

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        # 1. Parse image uploads
        if "image" not in request.files:
            return jsonify({"error": "No image file provided."}), 400
        
        file = request.files["image"]
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image_bgr is None:
            return jsonify({"error": "Failed to decode uploaded image."}), 400
        
        # 2. Parse form parameters
        conf = float(request.form.get("conf", 0.35))
        restrict_bed = request.form.get("restrict_bed", "true").lower() == "true"
        include_walls = request.form.get("include_walls", "true").lower() == "true"
        depth_source = request.form.get("depth_source", "monocular")
        depth_scale = float(request.form.get("depth_scale", 5.0))
        voxel_size = float(request.form.get("voxel_size", 0.01))
        show_mesh = request.form.get("show_mesh", "true").lower() == "true"
        save_outputs = request.form.get("save_outputs", "true").lower() == "true"

        # 3. Handle external depth if chosen
        depth_uploaded = None
        if depth_source == "external":
            if "depth_image" not in request.files:
                return jsonify({"error": "Depth source set to external, but no depth_image file was uploaded."}), 400
            depth_file = request.files["depth_image"]
            depth_filename = depth_file.filename.lower()
            depth_bytes = depth_file.read()
            
            if depth_filename.endswith(".npy"):
                depth_map_external = np.frombuffer(depth_bytes, dtype=np.float32)
                # Note: reshaping would need shape info, but we assume it's standard images mostly.
                # If we cannot reshape, we decode as image.
                try:
                    # Try reading as raw numpy array file
                    import io
                    depth_map_external = np.load(io.BytesIO(depth_bytes))
                except Exception:
                    return jsonify({"error": "Could not read .npy file. Ensure it is a valid 2D numpy array."}), 400
            else:
                depth_arr = np.frombuffer(depth_bytes, np.uint8)
                depth_raw = cv2.imdecode(depth_arr, cv2.IMREAD_UNCHANGED)
                if depth_raw is None:
                    return jsonify({"error": "Failed to decode uploaded depth map image."}), 400
                if depth_raw.ndim == 3:
                    depth_raw = cv2.cvtColor(depth_raw, cv2.COLOR_BGR2GRAY)
                depth_map_external = depth_raw.astype(np.float32)
            
            depth_provider = ExternalDepthProvider(
                depth_map=depth_map_external,
                source_name="External depth map (LiDAR-ready)"
            )
        else:
            depth_provider = get_depth_provider_mono_cached()

        # 4. Run carryback pipeline
        seg_model = get_segmenter_cached()
        seg = seg_model.predict(
            image_bgr=image_bgr,
            conf=conf,
            restrict_to_bed=restrict_bed,
            include_walls=include_walls
        )
        
        depth = depth_provider.estimate(image_bgr=image_bgr)
        
        masked_depth = depth.depth_map.copy()
        masked_depth[seg.carryback_mask == 0] = 0.0

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pcd = masked_depth_to_pointcloud(
            image_rgb=image_rgb,
            depth_map=masked_depth,
            mask=seg.carryback_mask,
            depth_scale=depth_scale
        )
        pcd = clean_pointcloud(pcd, voxel_size=voxel_size)
        mesh = generate_mesh(pcd) if show_mesh else None
        
        volume = estimate_relative_volume(pcd)

        # 5. Build ThreeJS payload
        threejs_payload = build_twin_payload(
            image_rgb=image_rgb,
            mask=seg.carryback_mask,
            masked_depth=masked_depth,
            include_walls=include_walls
        )

        # 6. Build preview images as base64
        original_b64 = image_to_base64(image_rgb)
        mask_preview = build_mask_preview(image_bgr, seg.carryback_mask, seg.bed_roi, seg.bed_regions)
        mask_b64 = image_to_base64(mask_preview)
        
        depth_color = depth_to_colormap(depth.depth_map)
        depth_b64 = image_to_base64(depth_color)
        
        masked_depth_color = depth_to_colormap(depth.depth_map, mask=seg.carryback_mask)
        masked_depth_b64 = image_to_base64(masked_depth_color)

        saved_path_str = ""
        # 7. Save outputs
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
            
            # Save stats info
            stats = {
                "estimated_relative_volume": float(volume),
                "confidence": float(seg.confidence),
                "depth_source": depth.source_name,
                "timestamp": datetime.now().isoformat(),
            }
            with open(out_dir / "stats.json", "w") as f:
                json.dump(stats, f, indent=2)
            
            saved_path_str = str(out_dir)

        return jsonify({
            "confidence": float(seg.confidence),
            "volume": float(volume),
            "original_image": original_b64,
            "mask_image": mask_b64,
            "depth_image": depth_b64,
            "masked_depth_image": masked_depth_b64,
            "threejs_payload": threejs_payload,
            "depth_source": depth.source_name,
            "saved_dir": saved_path_str
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Internal pipeline error: {str(e)}"}), 500

@app.route("/api/runs", methods=["GET"])
def get_runs():
    """List run directories and their stats.json content."""
    runs_dir = Path("runs") / "digital_twin"
    if not runs_dir.exists():
        return jsonify([])
    
    runs_list = []
    for d in sorted(runs_dir.iterdir(), key=os.path.getmtime, reverse=True):
        if not d.is_dir():
            continue
        stats_file = d / "stats.json"
        run_info = {"id": d.name, "path": str(d)}
        if stats_file.exists():
            try:
                with open(stats_file) as f:
                    run_info.update(json.load(f))
            except Exception:
                pass
        else:
            # Fallback to volume.txt if stats.json doesn't exist
            txt_file = d / "volume.txt"
            if txt_file.exists():
                try:
                    for line in txt_file.read_text().splitlines():
                        if "=" in line:
                            k, v = line.split("=", 1)
                            if k == "estimated_relative_volume":
                                run_info["estimated_relative_volume"] = float(v)
                            elif k == "confidence":
                                run_info["confidence"] = float(v)
                            elif k == "depth_source":
                                run_info["depth_source"] = v
                except Exception:
                    pass
        runs_list.append(run_info)
    return jsonify(runs_list)

def main() -> int:
    parser = argparse.ArgumentParser(description="Start the Carry-Back Digital Twin Web Server.")
    parser.add_argument("--port", type=int, default=5000, help="Port to run the server on (default: 5000)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--test", action="store_true", help="Run a syntax and load test, then exit.")
    args = parser.parse_args()

    # Pre-load segmenter to fail fast if weights are missing
    try:
        print("Initializing Carry-Back Segmenter...")
        get_segmenter_cached()
        print("Segmenter loaded successfully.")
    except FileNotFoundError as exc:
        print(f"\n[ERROR] Model weights missing:\n{exc}\nPlease run train.py first.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[ERROR] Failed to load model:\n{exc}", file=sys.stderr)
        return 1

    if args.test:
        print("[TEST SUCCESS] All modules imported and segmenter preloaded successfully.")
        return 0

    print("Starting server...")
    # Generate static assets folder if not exist
    Path("static").mkdir(exist_ok=True)
    
    # Auto-open browser
    url = f"http://{args.host}:{args.port}"
    try:
        webbrowser.open_new_tab(url)
    except Exception:
        pass
    
    app.run(host=args.host, port=args.port, debug=False)
    return 0

if __name__ == "__main__":
    sys.exit(main())
