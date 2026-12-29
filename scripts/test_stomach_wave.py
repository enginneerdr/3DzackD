#!/usr/bin/env python3
"""Standalone 4-second stomach peristalsis mesh-deformation test.

Downloads BodyParts3D FMA7148.stl (stomach), keeps the camera completely still
(framed so the stomach fills ~75% of the frame width), and deforms the stomach
mesh vertices across 48 frames (12 fps = 4.0s) with a full-ring peristaltic
squeeze wave (both outer and inner curves move inward clearly).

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
SAMPLES = 28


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
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")

    # Configure both default stops BEFORE inserting mid-stop so no white stop remains at 1.0
    e_bot = ramp.color_ramp.elements[0]
    e_top = ramp.color_ramp.elements[1]
    e_bot.position = 0.0
    e_bot.color = (0.015, 0.032, 0.068, 1.0)
    e_top.position = 1.0
    e_top.color = (0.020, 0.042, 0.088, 1.0)
    e_mid = ramp.color_ramp.elements.new(0.50)
    e_mid.color = (0.070, 0.145, 0.235, 1.0)

    nt.links.new(tex_coord.outputs["Window"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.55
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

    e = max(16.0, (radius ** 2) * 42.0)
    # One strong side light for rich 3D sculpting & deep shadow falloff
    add_area("SideKey", Vector((-2.8, -1.1, 1.1)), e * 2.40, (1.0, 0.93, 0.86), radius * 1.9)
    # Crisp cool rim light behind-right to separate edges cleanly
    add_area("RimLight", Vector((2.3, 2.3, 1.0)), e * 3.40, (0.68, 0.90, 1.0), radius * 1.4)


def build_stomach_material() -> bpy.types.Material:
    """Deeper, richer living red-pink tissue with soft wet shine and fine organic bumps."""
    mat = bpy.data.materials.new("StomachWaveMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    bsdf.inputs["Base Color"].default_value = (0.56, 0.10, 0.13, 1.0)
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.25
    for s_name in ("Subsurface Weight", "Subsurface"):
        if s_name in bsdf.inputs:
            bsdf.inputs[s_name].default_value = 0.30
            break
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.05
    for c_name in ("Coat Weight", "Clearcoat"):
        if c_name in bsdf.inputs:
            bsdf.inputs[c_name].default_value = 0.42
            break
    for cr_name in ("Coat Roughness", "Clearcoat Roughness"):
        if cr_name in bsdf.inputs:
            bsdf.inputs[cr_name].default_value = 0.18
            break

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 28.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.56
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.045
    bump.inputs["Distance"].default_value = 0.012

    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_curved_centerline(rest_coords: list[Vector], mn: Vector, sz: Vector, num_samples: int = 80) -> list[Vector]:
    """Compute a smooth 3D centerline along the stomach's J-curve (upper body -> pylorus)."""
    pivot_x = mn.x + sz.x * 0.24
    pivot_z = mn.z + sz.z * 0.58

    tagged: list[tuple[float, Vector]] = []
    for v in rest_coords:
        ang = math.atan2(v.z - pivot_z, v.x - pivot_x)
        cw = (2.356 - ang) % (2.0 * math.pi)
        tagged.append((cw, v))

    tagged.sort(key=lambda x: x[0])
    min_cw = tagged[0][0]
    max_cw = tagged[-1][0]
    span_cw = max(max_cw - min_cw, 1e-6)

    raw_pts: list[Vector] = []
    win_half = span_cw * 0.08
    for i in range(num_samples):
        target = min_cw + span_cw * (i / (num_samples - 1))
        pts = [v for cw, v in tagged if abs(cw - target) <= win_half]
        if not pts:
            pts = [v for _, v in sorted(tagged, key=lambda x: abs(x[0] - target))[:12]]
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        zs = [p.z for p in pts]
        raw_pts.append(Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5)))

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
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.filter_width = 1.65
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2

    # Enable OpenImageDenoise when compiled into Blender (e.g. Blender 5.0 on CI)
    try:
        scene.cycles.use_denoising = True
        if hasattr(scene.cycles, "denoiser"):
            avail = [i.identifier for i in scene.cycles.bl_rna.properties["denoiser"].enum_items]
            if "OPENIMAGEDENOISE" in avail:
                scene.cycles.denoiser = "OPENIMAGEDENOISE"
            elif not avail:
                scene.cycles.use_denoising = False
    except Exception:
        scene.cycles.use_denoising = False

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

    post_smooth = obj.modifiers.new("PostDeformSmooth", "SMOOTH")
    post_smooth.factor = 0.50
    post_smooth.iterations = 4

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

    # Smooth both s and cl_pt across mesh topology so outer & inner walls contract cleanly together
    bm_topo = bmesh.new()
    bm_topo.from_mesh(obj.data)
    bm_topo.verts.ensure_lookup_table()
    neighbors = [[e.other_vert(v).index for e in v.link_edges] for v in bm_topo.verts]
    bm_topo.free()
    for _ in range(16):
        new_s = list(vert_s)
        new_cl = list(vert_cl_pt)
        for idx, nbs in enumerate(neighbors):
            if not nbs:
                continue
            avg_s = sum(vert_s[nb] for nb in nbs) / len(nbs)
            avg_cl = sum((vert_cl_pt[nb] for nb in nbs), Vector((0.0, 0.0, 0.0))) / len(nbs)
            new_s[idx] = vert_s[idx] * 0.45 + avg_s * 0.55
            new_cl[idx] = vert_cl_pt[idx] * 0.45 + avg_cl * 0.55
        vert_s = new_s
        vert_cl_pt = new_cl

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
        wave_s = -0.22 + 1.44 * t
        bulge_s = wave_s + 0.28

        mesh_verts = obj.data.vertices
        for idx, rv in enumerate(rest_coords):
            s = vert_s[idx]
            c_loc = vert_cl_pt[idx]
            radial = rv - c_loc

            # Full-ring 38% radial squeeze so BOTH outer and inner outlines visibly narrow
            pinch = math.exp(-((s - wave_s) / 0.21) ** 2)
            bulge = math.exp(-((s - bulge_s) / 0.24) ** 2)
            scale_r = 1.0 - 0.38 * pinch + 0.05 * bulge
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
                "hqdn3d=2.0:2.0:3.0:3.0,format=yuv420p",
                "-r",
                str(FPS),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "19",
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
