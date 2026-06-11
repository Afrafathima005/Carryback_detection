"""
Visualization helpers for Digital Twin MVP.
"""

from __future__ import annotations

import base64
import json

import cv2
import numpy as np
import open3d as o3d
import plotly.graph_objects as go

from twin_builder import build_twin_payload


def build_mask_preview(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    bed_roi: np.ndarray | None = None,
    bed_regions: dict | None = None,
) -> np.ndarray:
    """Overlay carry-back: blue=floor, purple=walls."""
    overlay = image_bgr.copy()
    if bed_regions is not None:
        z = np.zeros_like(mask)
        wall_zone = (
            bed_regions.get("back_wall", z)
            | bed_regions.get("left_wall", z)
            | bed_regions.get("right_wall", z)
        ).astype(bool)
        floor_zone = bed_regions.get("floor", z).astype(bool)
        m = mask > 0
        wall_color = np.zeros_like(image_bgr)
        wall_color[:, :, 0] = 180
        wall_color[:, :, 2] = 255
        floor_color = np.zeros_like(image_bgr)
        floor_color[:, :, 0] = 255
        if np.any(m & wall_zone):
            overlay[m & wall_zone] = cv2.addWeighted(image_bgr, 0.45, wall_color, 0.55, 0)[m & wall_zone]
        if np.any(m & floor_zone):
            overlay[m & floor_zone] = cv2.addWeighted(image_bgr, 0.45, floor_color, 0.55, 0)[m & floor_zone]
    else:
        color = np.zeros_like(image_bgr)
        color[:, :, 0] = 255
        mask_bool = mask > 0
        overlay[mask_bool] = cv2.addWeighted(image_bgr, 0.55, color, 0.45, 0)[mask_bool]

    if bed_roi is not None:
        contours, _ = cv2.findContours(bed_roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def depth_to_colormap(depth_map: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    depth_norm = np.clip(depth_map, 0.0, 1.0)
    depth_uint8 = (depth_norm * 255).astype(np.uint8)
    colored = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_TURBO)
    if mask is not None:
        masked = np.zeros_like(colored)
        masked[mask > 0] = colored[mask > 0]
        colored = masked
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def pointcloud_to_figure(pcd: o3d.geometry.PointCloud) -> go.Figure:
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if len(pcd.colors) else None
    if points.size == 0:
        fig = go.Figure()
        fig.update_layout(title="No carry-back points reconstructed.")
        return fig

    if colors is None or colors.size == 0:
        marker = dict(size=2, color=points[:, 2], colorscale="Turbo", opacity=0.95)
    else:
        rgb = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
        color_strings = [f"rgb({r},{g},{b})" for r, g, b in rgb]
        marker = dict(size=2, color=color_strings, opacity=0.95)

    fig = go.Figure(
        data=[go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers", marker=marker)]
    )
    fig.update_layout(scene=dict(aspectmode="data"), margin=dict(l=0, r=0, b=0, t=30), title="Carry-Back Point Cloud")
    return fig


def mesh_to_figure(mesh: o3d.geometry.TriangleMesh | None) -> go.Figure | None:
    if mesh is None:
        return None
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    if vertices.size == 0 or triangles.size == 0:
        return None
    fig = go.Figure(
        data=[
            go.Mesh3d(
                x=vertices[:, 0],
                y=vertices[:, 1],
                z=vertices[:, 2],
                i=triangles[:, 0],
                j=triangles[:, 1],
                k=triangles[:, 2],
                color="royalblue",
                opacity=0.85,
            )
        ]
    )
    fig.update_layout(scene=dict(aspectmode="data"), margin=dict(l=0, r=0, b=0, t=30), title="Carry-Back Surface Mesh")
    return fig


def build_threejs_twin_html(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    masked_depth: np.ndarray | None = None,
    include_walls: bool = True,
    model_url: str = "",
) -> str:
    """Digital twin: floor height mesh + optional wall carry-back textures."""
    twin = build_twin_payload(image_rgb, mask, masked_depth, include_walls=include_walls)
    twin_json = json.dumps(twin)
    model_url_safe = model_url.strip()

    html = f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <style>
    html, body, #root {{ margin:0; width:100%; height:100%; overflow:hidden; background:#0a0e14; }}
    #err {{ position:absolute; left:10px; top:10px; color:#ff6b6b; font:12px monospace; z-index:20; }}
  </style>
</head>
<body>
  <div id="root"></div>
  <div id="err"></div>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/GLTFLoader.js"></script>
  <script>
    const root = document.getElementById('root');
    const errEl = document.getElementById('err');
    const showErr = (m) => {{ console.error(m); errEl.textContent = String(m); }};

    const BED = {{
      cx: -1.05, cy: 1.72, cz: 0.0,
      len: 4.2, wid: 2.2,
      tiltZ: -0.06
    }};

    function buildTruck() {{
      const truck = new THREE.Group();
      const yellow = new THREE.MeshStandardMaterial({{ color: 0xf4c430, metalness: 0.3, roughness: 0.65 }});
      const dark = new THREE.MeshStandardMaterial({{ color: 0x2a3038, metalness: 0.55, roughness: 0.5 }});
      const steel = new THREE.MeshStandardMaterial({{ color: 0x8f98a3, metalness: 0.65, roughness: 0.38 }});
      const glass = new THREE.MeshStandardMaterial({{ color: 0x6eaee0, transparent: true, opacity: 0.55 }});

      const chassis = new THREE.Mesh(new THREE.BoxGeometry(6.6, 0.5, 2.7), dark);
      chassis.position.set(0, 0.92, 0);
      truck.add(chassis);

      const hood = new THREE.Mesh(new THREE.BoxGeometry(1.7, 0.7, 2.4), yellow);
      hood.position.set(2.35, 1.32, 0);
      truck.add(hood);

      const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.25, 2.1), yellow);
      cabin.position.set(1.45, 1.85, 0);
      truck.add(cabin);

      const windshield = new THREE.Mesh(new THREE.PlaneGeometry(1.0, 0.7), glass);
      windshield.position.set(2.18, 1.92, 0);
      windshield.rotation.y = -Math.PI / 2;
      truck.add(windshield);

      const bedGroup = new THREE.Group();
      bedGroup.position.set(BED.cx, BED.cy, BED.cz);
      bedGroup.rotation.z = BED.tiltZ;
      truck.add(bedGroup);

      const floor = new THREE.Mesh(new THREE.BoxGeometry(BED.len, 0.12, BED.wid), steel);
      floor.position.set(0, -0.06, 0);
      bedGroup.add(floor);

      const wallH = 0.85;
      const leftWall = new THREE.Mesh(new THREE.BoxGeometry(BED.len, wallH, 0.12), steel);
      leftWall.position.set(0, wallH / 2, BED.wid / 2);
      bedGroup.add(leftWall);

      const rightWall = leftWall.clone();
      rightWall.position.z = -BED.wid / 2;
      bedGroup.add(rightWall);

      const tail = new THREE.Mesh(new THREE.BoxGeometry(0.12, wallH, BED.wid), steel);
      tail.position.set(-BED.len / 2, wallH / 2, 0);
      bedGroup.add(tail);

      const makeWheel = (x, y, z) => {{
        const tyre = new THREE.Mesh(
          new THREE.CylinderGeometry(0.58, 0.58, 0.46, 24),
          new THREE.MeshStandardMaterial({{ color: 0x151515, roughness: 0.95 }})
        );
        tyre.rotation.z = Math.PI / 2;
        tyre.position.set(x, y, z);
        truck.add(tyre);
      }};
      const wy = 0.58;
      [[-2.4, wy, 1.28], [-2.4, wy, -1.28], [-0.4, wy, 1.28], [-0.4, wy, -1.28], [2.0, wy, 1.28], [2.0, wy, -1.28]]
        .forEach(([x, y, z]) => makeWheel(x, y, z));

      return {{ truck, bedGroup }};
    }}

    function buildCarrybackMesh(bedGroup, data) {{
      if (!data) return;
      const grid = data.grid;
      const geo = new THREE.PlaneGeometry(BED.len * 0.92, BED.wid * 0.88, grid - 1, grid - 1);
      geo.rotateX(-Math.PI / 2);

      const pos = geo.attributes.position;
      const colors = [];
      for (let i = 0; i < pos.count; i++) {{
        const h = data.heights[i] || 0;
        const a = data.alphas[i] || 0;
        const c = data.colors[i] || [0.56, 0.58, 0.62];
        if (a < 0.12) {{
          pos.setY(i, 0);
          colors.push(0.56, 0.58, 0.62);
        }} else {{
          pos.setY(i, h);
          colors.push(c[0], c[1], c[2]);
        }}
      }}
      geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
      geo.computeVertexNormals();

      const mat = new THREE.MeshStandardMaterial({{
        vertexColors: true,
        roughness: 0.92,
        metalness: 0.03,
        flatShading: false,
        side: THREE.DoubleSide
      }});

      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(0, 0.02, 0);
      bedGroup.add(mesh);
    }}

    function applyWallTextures(bedGroup, walls) {{
      if (!walls) return;
      const texLoader = new THREE.TextureLoader();
      const wallH = 0.85;
      const add = (url, w, h, x, y, z, rx, ry, rz) => {{
        if (!url) return;
        texLoader.load(url, (tex) => {{
          tex.encoding = THREE.sRGBEncoding;
          const mat = new THREE.MeshStandardMaterial({{
            map: tex, transparent: true, alphaTest: 0.12,
            roughness: 0.9, metalness: 0.05, side: THREE.DoubleSide
          }});
          const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
          p.position.set(x, y, z);
          p.rotation.set(rx, ry, rz);
          bedGroup.add(p);
        }});
      }};
      add(walls.back_wall, BED.wid * 0.92, wallH, BED.len / 2 - 0.02, 0.38, 0, 0, -Math.PI / 2, 0);
      add(walls.left_wall, BED.len * 0.92, wallH, 0, 0.38, BED.wid / 2 - 0.02, 0, Math.PI, 0);
      add(walls.right_wall, BED.len * 0.92, wallH, 0, 0.38, -BED.wid / 2 + 0.02, 0, 0, 0);
    }}

    try {{
      if (!window.THREE) throw new Error('THREE failed to load');

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x0a0e14);
      scene.fog = new THREE.Fog(0x0a0e14, 18, 45);

      const camera = new THREE.PerspectiveCamera(52, root.clientWidth / root.clientHeight, 0.05, 200);
      camera.position.set(5.5, 3.2, 7.0);

      const renderer = new THREE.WebGLRenderer({{ antialias: true }});
      renderer.setSize(root.clientWidth, root.clientHeight);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.shadowMap.enabled = true;
      root.appendChild(renderer.domElement);

      const controls = new THREE.OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.target.set(-0.5, 1.6, 0);

      scene.add(new THREE.HemisphereLight(0xddeeff, 0x223344, 0.65));
      const sun = new THREE.DirectionalLight(0xffffff, 1.05);
      sun.position.set(8, 12, 6);
      sun.castShadow = true;
      scene.add(sun);

      const ground = new THREE.Mesh(
        new THREE.PlaneGeometry(80, 80),
        new THREE.MeshStandardMaterial({{ color: 0x1a2430, roughness: 1.0 }})
      );
      ground.rotation.x = -Math.PI / 2;
      scene.add(ground);

      const grid = new THREE.GridHelper(30, 30, 0x3a5068, 0x243040);
      scene.add(grid);

      const {{ truck, bedGroup }} = buildTruck();
      scene.add(truck);

      const modelUrl = {repr(model_url_safe)};
      if (modelUrl) {{
        new THREE.GLTFLoader().load(modelUrl, (gltf) => scene.add(gltf.scene),
          undefined, (e) => showErr('GLB load failed: ' + (e?.message || e)));
      }}

      const twinData = {twin_json};
      buildCarrybackMesh(bedGroup, twinData.floor);
      applyWallTextures(bedGroup, twinData.walls);

      const onResize = () => {{
        camera.aspect = root.clientWidth / root.clientHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(root.clientWidth, root.clientHeight);
      }};
      window.addEventListener('resize', onResize);

      (function animate() {{
        controls.update();
        renderer.render(scene, camera);
        requestAnimationFrame(animate);
      }})();
    }} catch (e) {{
      showErr('Three.js runtime error: ' + (e?.message || e));
    }}
  </script>
</body>
</html>
"""
    return html
