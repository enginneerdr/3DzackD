#!/usr/bin/env python3
"""Standalone 4-second stomach peristalsis mesh-deformation test.

Downloads BodyParts3D FMA7148.stl (stomach), keeps the camera completely still
(framed so the stomach fills ~75% of the frame width), and deforms the stomach
mesh vertices across 48 frames (12 fps = 4.0s) along a smooth curved 3D
centerline from the upper body to the pylorus (max 25% squeeze, wide soft
falloff, smoothed mesh with zero tearing).

Usage:
  blender --background --python-exit-code 1 --python scripts/test_stomach_wave.py
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import urllib.request
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

ROOT_DIR = Path(__file__).resolve().parent.parent
STL_URL = (
    "https://raw.githubusercontent.com/Kevin-Mattheus-Moerman/BodyParts3D/"
    "master/assets/BodyParts3D_data/stl/FMA7148.stl"
)
OUT_DIR = ROOT_DIR / "output" / "test_stomach_wave"
FRAMES_DIR = OUT_DIR / "frames"
STL_PATH = OUT_DIR / "FMA7148.stl"

WIDTH = 540
HEIGHT = 960
FPS = 12
TOTAL_FRAMES = 48
SAMPLES = 10


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=str, default="", help="Optional comma-separated frame indices for local check")
    p.add_argument("--skip-encode", action="store_true", help="Skip FFmpeg MP4 encoding")
    return p.parse_args(argv)


def download_stomach_stl(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    print(f"[test] Downloading FMA7148.stl from {STL_URL} ...", flush=True)
    req = urllib.request.Request(STL_URL, headers={"User-Agent": "3DzackD-wave-test/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if len(data) < 10_000:
        raise RuntimeError(f"Downloaded STL too small ({len(data)} bytes)")
    dest.write_bytes(data)
    return dest


def import_stl(path: Path) -> bpy.types.Object:
    before = set(bpy.data.objects)
    if hasattr(bpy.ops.wm, "stl_import"):
        bpy.ops.wm.stl_import(filepath=str(path))
    else:
        bpy.ops.import_mesh.stl(filepath=str(path))
    added = [o for o in bpy.data.objects if o not in before]
    if not added:
        raise RuntimeError(f"Failed to import {path}")
    obj = added[0]
    if obj.data and obj.data.users > 1:
        obj.data = obj.data.copy()
    return obj


def setup_world_and_lights(center: Vector, radius: float) -> None:
    world = bpy.data.worlds.new("WaveWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.04, 0.09, 0.14, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    def add_area(name: str, offset: Vector, energy: float, color: tuple[float, float, float], size: float) -> None:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.shape = "DISK"
        ldata.size = size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        bpy.context.scene.collection.objects.link(lobj)
        lobj.location = center + offset * radius
        lobj.rotation_euler = (center - lobj.location).to_track_quat("-Z", "Y").to_euler()

    e = max(14.0, (radius ** 2) * 36.0)
    add_area("Key", Vector((-1.8, -2.4, 1.8)), e * 1.6, (1.0, 0.94, 0.87), radius * 2.2)
    add_area("Rim", Vector((2.2, 1.8, 1.2)), e * 2.2, (0.55, 0.88, 1.0), radius * 1.6)
    add_area("Fill", Vector((2.0, -2.0, -0.5)), e * 0.5, (0.7, 0.82, 0.95), radius * 2.6)


def build_stomach_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("StomachWaveMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.64, 0.14, 0.16, 1.0)
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.24
    for s_name in ("Subsurface Weight", "Subsurface"):
        if s_name in bsdf.inputs:
            bsdf.inputs[s_name].default_value = 0.30
            break
    for c_name in ("Coat Weight", "Clearcoat"):
        if c_name in bsdf.inputs:
            bsdf.inputs[c_name].default_value = 0.55
            break
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_curved_centerline(rest_coords: list[Vector], mn: Vector, sz: Vector, num_samples: int = 80) -> list[Vector]:
    """Compute a smooth 3D centerline along the stomach's J-curve (upper body -> pylorus)."""
    # Inner lesser-curvature pivot around which the stomach J-curve wraps
    pivot_x = mn.x + sz.x * 0.24
    pivot_z = mn.z + sz.z * 0.58

    # Unwrap angle clockwise from upper body/fundus (~ +115 deg) down to pylorus (~ -145 deg)
    tagged: list[tuple[float, Vector]] = []
    for v in rest_coords:
        ang = math.atan2(v.z - pivot_z, v.x - pivot_x)  # [-pi, pi]
        # Shift cut to +135 deg (+2.356 rad) so upper-left -> right -> bottom-left is monotonic
        cw = (2.356 - ang) % (2.0 * math.pi)
        tagged.append((cw, v))

    tagged.sort(key=lambda x: x[0])
    min_cw = tagged[0][0]
    max_cw = tagged[-1][0]
    span_cw = max(max_cw - min_cw, 1e-6)

    # Sample overlapping windows along the unwrapped curve, then Gaussian-smooth the 3D points
    raw_pts: list[Vector] = []
    win_half = span_cw * 0.08
    for i in range(num_samples):
        target = min_cw + span_cw * (i / (num_samples - 1))
        pts = [v for cw, v in tagged if abs(cw - target) <= win_half]
        if not pts:
            # Fallback to nearest 12 vertices
            pts = [v for _, v in sorted(tagged, key=lambda x: abs(x[0] - target))[:12]]
        raw_pts.append(sum(pts, Vector((0.0, 0.0, 0.0))) / len(pts))

    # Multi-pass Gaussian smoothing so the centerline has zero kinks
    pts_s = list(raw_pts)
    for _ in range(6):
        nxt = [pts_s[0]]
        for i in range(1, num_samples - 1):
            nxt.append(pts_s[i - 1] * 0.25 + pts_s[i] * 0.50 + pts_s[i + 1] * 0.25)
        nxt.append(pts_s[-1])
        pts_s = nxt
    return pts_s


def main() -> int:
    args = parse_args()
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    stl_file = download_stomach_stl(STL_PATH)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.04
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 2
    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    obj = import_stl(stl_file)
    obj.name = "Stomach"
    obj.scale = (0.01, 0.01, 0.01)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(scale=True)

    # Weld STL vertices and subdivide once for smooth organic deformation
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()

    sub = obj.modifiers.new("Sub", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    bpy.ops.object.modifier_apply(modifier="Sub")

    # Center at origin
    verts_w = [v.co.copy() for v in obj.data.vertices]
    mn = Vector((min(v.x for v in verts_w), min(v.y for v in verts_w), min(v.z for v in verts_w)))
    mx = Vector((max(v.x for v in verts_w), max(v.y for v in verts_w), max(v.z for v in verts_w)))
    offset = (mn + mx) * 0.5
    for v in obj.data.vertices:
        v.co -= offset
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.update()
    obj.data.materials.append(build_stomach_material())

    # Add a live post-deformation SMOOTH modifier so there are zero spikes or folds
    post_smooth = obj.modifiers.new("PostDeformSmooth", "SMOOTH")
    post_smooth.factor = 0.45
    post_smooth.iterations = 3

    # Precompute rest coordinates & map every vertex to its closest point on the curved 3D centerline
    rest_coords = [v.co.copy() for v in obj.data.vertices]
    mn = Vector((min(v.x for v in rest_coords), min(v.y for v in rest_coords), min(v.z for v in rest_coords)))
    mx = Vector((max(v.x for v in rest_coords), max(v.y for v in rest_coords), max(v.z for v in rest_coords)))
    sz = mx - mn
    radius = max(sz.length * 0.5, 0.5)

    centerline = build_curved_centerline(rest_coords, mn, sz, num_samples=80)
    n_cl = len(centerline)

    vert_s: list[float] = []
    vert_cl_pt: list[Vector] = []
    for rv in rest_coords:
        best_i = 0
        best_d = 1e9
        for ci, cp in enumerate(centerline):
            d = (rv - cp).length_squared
            if d < best_d:
                best_d = d
                best_i = ci
        vert_s.append(best_i / (n_cl - 1))
        vert_cl_pt.append(centerline[best_i])

    setup_world_and_lights(Vector((0.0, 0.0, 0.0)), radius)

    # Completely still camera facing -Y, positioned so stomach fills ~75% of frame width
    sensor_w = 36.0
    lens_mm = 48.0
    cam_data = bpy.data.cameras.new("StaticCam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = sensor_w
    cam_data.lens = lens_mm
    cam = bpy.data.objects.new("StaticCam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    cam_dist = sz.x / (0.75 * (sensor_w / lens_mm))
    cam.location = Vector((0.0, -cam_dist, 0.0))
    cam.rotation_euler = (Vector((0.0, 0.0, 0.0)) - cam.location).to_track_quat("-Z", "Y").to_euler()

    if args.frames.strip():
        frame_indices = [int(x) for x in args.frames.split(",") if x.strip().isdigit()]
    else:
        frame_indices = list(range(TOTAL_FRAMES))

    for f in frame_indices:
        if f < 0 or f >= TOTAL_FRAMES:
            continue
        t = f / (TOTAL_FRAMES - 1)
        # Wide, soft peristaltic squeeze wave traveling smoothly from upper body (s=0) to pylorus (s=1)
        wave_s = -0.22 + 1.44 * t
        bulge_s = wave_s + 0.28

        mesh_verts = obj.data.vertices
        for idx, rv in enumerate(rest_coords):
            s = vert_s[idx]
            c_loc = vert_cl_pt[idx]
            radial = rv - c_loc

            # Wide soft Gaussian falloff (sigma=0.22) + max 25% squeeze so neighbors move together
            pinch = math.exp(-((s - wave_s) / 0.22) ** 2)
            bulge = math.exp(-((s - bulge_s) / 0.24) ** 2)
            scale_r = 1.0 - 0.25 * pinch + 0.06 * bulge
            mesh_verts[idx].co = c_loc + radial * scale_r

        obj.data.update()
        out_png = FRAMES_DIR / f"frame_{f:04d}.png"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        print(f"[test] Frame {f + 1}/{TOTAL_FRAMES} (wave_s={wave_s:.2f})", flush=True)

    if not args.skip_encode and not args.frames.strip():
        mp4_path = OUT_DIR / "stomach_wave.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                str(FPS),
                "-i",
                str(FRAMES_DIR / "frame_%04d.png"),
                "-vf",
                "hqdn3d=1.2:1.2:2.0:2.0,format=yuv420p",
                "-r",
                str(FPS),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                str(mp4_path),
            ],
            check=True,
        )
        print(f"[test] Saved MP4: {mp4_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
