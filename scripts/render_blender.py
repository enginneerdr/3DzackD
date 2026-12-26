#!/usr/bin/env python3
"""Headless Blender Cycles renderer for anatomically accurate Zack D.-style 3D Shorts.

Uses verified BodyParts3D (© DBCLS, CC BY 4.0) STL meshes mapped in
assets/anatomy_catalog.json — zero guessed organ shapes.

Usage:
  blender --background --python scripts/render_blender.py -- \
    --topic-id stomach-acid-self-digest \
    --output-dir output/stomach-acid-self-digest \
    --num-scenes 6 \
    --width 1080 --height 1920 \
    --samples 24 \
    --frames-per-scene 1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import urllib.request
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

ROOT_DIR = Path(__file__).resolve().parent.parent
CATALOG_FILE = ROOT_DIR / "assets" / "anatomy_catalog.json"
MESH_CACHE_DIR = ROOT_DIR / "assets" / "meshes"

MM_TO_SCENE = 0.01  # 100 mm -> 1.0 Blender unit (ideal for SSS/softbox/DoF)


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-scenes", type=int, default=6)
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1920)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--frames-per-scene", type=int, default=1)
    parser.add_argument("--scenes", type=str, default="", help="Optional comma-separated 0-based scene indices")
    return parser.parse_args(argv)


def hex_to_rgba(hx: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    hx = hx.lstrip("#")
    r = int(hx[0:2], 16) / 255.0
    g = int(hx[2:4], 16) / 255.0
    b = int(hx[4:6], 16) / 255.0
    # sRGB -> linear approximation for accurate Cycles colors
    def s2l(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (s2l(r), s2l(g), s2l(b), alpha)


def set_bsdf(bsdf, names: tuple[str, ...], value) -> None:
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return


def download_stl(fma_id: str, base_url: str) -> Path:
    MESH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = MESH_CACHE_DIR / f"{fma_id}.stl"
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    url = base_url.format(fma=fma_id)
    tmp = dest.with_suffix(".stl.part")
    print(f"[blender] Downloading {fma_id}.stl ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "3DzackD-blender-pipeline/2.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if len(data) < 500:
        raise RuntimeError(f"Downloaded STL {fma_id}.stl too small ({len(data)} bytes)")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def import_stl_object(stl_path: Path, name: str) -> bpy.types.Object:
    before = set(bpy.data.objects)
    if hasattr(bpy.ops.wm, "stl_import"):
        bpy.ops.wm.stl_import(filepath=str(stl_path))
    else:
        bpy.ops.import_mesh.stl(filepath=str(stl_path))
    after = [o for o in bpy.data.objects if o not in before]
    if not after:
        raise RuntimeError(f"Failed to import {stl_path}")
    obj = after[0]
    obj.name = name
    if obj.data and obj.data.users > 1:
        obj.data = obj.data.copy()
    return obj


def polish_mesh(obj: bpy.types.Object, is_hero: bool = False) -> None:
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    # Apply smooth shading across all polygons
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    # Subtle smoothing & subdivision on lower-poly organic meshes (keeps Zack D. sculpted look)
    poly_count = len(mesh.polygons)
    if poly_count < 16000:
        sub = obj.modifiers.new(name="SmoothSub", type="SUBSURF")
        sub.levels = 1
        sub.render_levels = 1 if (is_hero or poly_count < 7000) else 0
    if is_hero and poly_count < 12000:
        sm = obj.modifiers.new(name="OrganicSmooth", type="SMOOTH")
        sm.factor = 0.35
        sm.iterations = 2


def world_bounds(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    bpy.context.view_layer.update()
    xs, ys, zs = [], [], []
    for obj in objs:
        if obj.type != "MESH":
            continue
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            xs.append(wc.x)
            ys.append(wc.y)
            zs.append(wc.z)
    if not xs:
        return Vector((-1, -1, -1)), Vector((1, 1, 1))
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def build_organic_material(
    name: str,
    color_hex: str,
    roughness: float = 0.30,
    sss: float = 0.30,
    alpha: float = 1.0,
    emission_hex: str | None = None,
    emission_strength: float = 0.0,
    bump_strength: float = 0.07,
    coat: float = 0.45,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    base_rgba = hex_to_rgba(color_hex, alpha=1.0)
    # Slight fresnel rim brightening so Zack D. silhouettes glow crisply
    rim_rgba = (
        min(1.0, base_rgba[0] * 1.28 + 0.04),
        min(1.0, base_rgba[1] * 1.25 + 0.03),
        min(1.0, base_rgba[2] * 1.32 + 0.05),
        1.0,
    )
    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.32
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = base_rgba
    mix.inputs["B"].default_value = rim_rgba
    links.new(lw.outputs["Facing"], mix.inputs["Factor"])
    links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    set_bsdf(bsdf, ("Roughness",), roughness)
    set_bsdf(bsdf, ("Subsurface Weight", "Subsurface"), sss)
    set_bsdf(bsdf, ("Subsurface Scale",), 0.08)
    set_bsdf(bsdf, ("Specular IOR Level", "Specular"), 0.58)
    set_bsdf(bsdf, ("Coat Weight", "Clearcoat"), coat if alpha >= 0.85 else 0.15)
    set_bsdf(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.16)
    set_bsdf(bsdf, ("Alpha",), alpha)

    if alpha < 0.99:
        mat.blend_method = "BLEND" if hasattr(mat, "blend_method") else "OPAQUE"

    if emission_hex and emission_strength > 0.0:
        set_bsdf(bsdf, ("Emission Color", "Emission"), hex_to_rgba(emission_hex, 1.0))
        set_bsdf(bsdf, ("Emission Strength",), emission_strength)

    if bump_strength > 0.001:
        tex_coord = nodes.new("ShaderNodeTexCoord")
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 18.0
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Roughness"].default_value = 0.55
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.02
        links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
        links.new(noise.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def build_cut_cap_material() -> bpy.types.Material:
    return build_organic_material(
        "CutawayCap",
        color_hex="#8E2D35",
        roughness=0.22,
        sss=0.18,
        alpha=1.0,
        bump_strength=0.10,
        coat=0.65,
    )


def build_studio_world() -> None:
    world = bpy.data.worlds.new("ZackDStudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputWorld")
    bg = nodes.new("ShaderNodeBackground")
    tex_coord = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = hex_to_rgba("#111C2B")
    e1 = ramp.color_ramp.elements.new(0.48)
    e1.color = hex_to_rgba("#22364E")
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = hex_to_rgba("#0D1622")

    links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])
    links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.10
    links.new(bg.outputs["Background"], out.inputs["Surface"])


def setup_studio_lights(center: Vector, radius: float) -> None:
    bpy.ops.object.select_all(action="DESELECT")

    def add_area(name: str, offset: Vector, energy: float, color_hex: str, size: float) -> bpy.types.Object:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.color = hex_to_rgba(color_hex)[:3]
        ldata.shape = "DISK"
        ldata.size = size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        bpy.context.scene.collection.objects.link(lobj)
        lobj.location = center + offset * radius
        direction = center - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    scale_e = max(12.0, (radius ** 2) * 38.0)
    # Warm Zack D. softbox key (upper-left front)
    add_area("KeyLight", Vector((-1.9, -2.4, 1.9)), energy=scale_e * 1.55, color_hex="#FFF1DE", size=radius * 2.3)
    # Crisp cool cyan rim light (rear-right) — signature 3D separation
    add_area("RimLight", Vector((2.3, 1.8, 1.3)), energy=scale_e * 2.35, color_hex="#7AD8FF", size=radius * 1.6)
    # Subtle soft fill (front-right lower)
    add_area("FillLight", Vector((2.2, -2.0, -0.5)), energy=scale_e * 0.50, color_hex="#A7C8E8", size=radius * 2.8)
    # Soft top kicker so cavities catch depth
    add_area("TopKicker", Vector((0.0, -0.6, 2.7)), energy=scale_e * 0.65, color_hex="#E2F0FF", size=radius * 1.8)


def create_camera(target: Vector) -> tuple[bpy.types.Object, bpy.types.Object]:
    cam_data = bpy.data.cameras.new("MainCam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = 48.0
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100.0
    cam = bpy.data.objects.new("MainCam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    empty = bpy.data.objects.new("CamTarget", None)
    empty.location = target
    bpy.context.scene.collection.objects.link(empty)

    track = cam.constraints.new(type="TRACK_TO")
    track.target = empty
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    return cam, empty


def apply_boolean_cutaway(
    obj: bpy.types.Object,
    axis: str,
    side: str,
    ratio: float,
    cap_mat: bpy.types.Material,
) -> bpy.types.Object:
    """Create a guaranteed-open hollow medical cutaway using bmesh bisect + SOLIDIFY rim."""
    mn, mx = world_bounds([obj])
    size = mx - mn

    if len(obj.data.materials) < 2:
        obj.data.materials.append(cap_mat)

    # Create a clean sliced duplicate mesh so the original intact organ stays pristine for exterior shots
    cut_mesh = obj.data.copy()
    cut_obj = obj.copy()
    cut_obj.data = cut_mesh
    cut_obj.name = f"{obj.name}_Cutaway"
    bpy.context.scene.collection.objects.link(cut_obj)

    # Bisect in world space so cutaway axis/ratio is exact regardless of local transforms
    bm = bmesh.new()
    bm.from_mesh(cut_mesh)
    bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts)

    if axis == "Y":
        cut_val = mn.y + size.y * ratio if side == "min" else mx.y - size.y * ratio
        plane_co = Vector((0.0, cut_val, 0.0))
        plane_no = Vector((0.0, -1.0 if side == "min" else 1.0, 0.0))
    else:
        cut_val = mn.x + size.x * ratio if side == "min" else mx.x - size.x * ratio
        plane_co = Vector((cut_val, 0.0, 0.0))
        plane_no = Vector((-1.0 if side == "min" else 1.0, 0.0, 0.0))

    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(
        bm,
        geom=geom,
        plane_co=plane_co,
        plane_no=plane_no,
        clear_outer=True,  # discard the front slice so cavity opens straight toward the camera!
    )
    bmesh.ops.transform(bm, matrix=obj.matrix_world.inverted(), verts=bm.verts)
    bm.to_mesh(cut_mesh)
    bm.free()

    cut_mesh.polygons.foreach_set("use_smooth", [True] * len(cut_mesh.polygons))
    cut_mesh.update()

    # Add crisp thick mucosal cutaway wall AFTER bisect (impossible to seal shut!)
    solid = cut_obj.modifiers.new(name="CutawayShell", type="SOLIDIFY")
    solid.thickness = max(size.x, size.y, size.z) * 0.028
    solid.offset = -1.0
    solid.use_even_offset = True
    solid.material_offset = 1
    solid.material_offset_rim = 1

    # Store link to intact object so main() can toggle cleanly per shot
    obj["cutaway_variant"] = cut_obj.name
    cut_obj.hide_render = True
    cut_obj.hide_viewport = True
    return cut_obj


def add_sphere(name: str, loc: Vector, radius: float, mat: bpy.types.Material, segments: int = 24) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=max(12, segments // 2), radius=radius, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.materials.append(mat)
    return obj


def add_gastric_fluid(stomach_obj: bpy.types.Object, with_gum: bool = False) -> list[bpy.types.Object]:
    mn, mx = world_bounds([stomach_obj])
    sz = mx - mn
    cx = (mn.x + mx.x) * 0.5 + sz.x * 0.14
    cy = (mn.y + mx.y) * 0.5 + sz.y * 0.12
    fluid_z = mn.z + sz.z * 0.36
    rx = sz.x * 0.25
    ry = sz.y * 0.19
    rz = sz.z * 0.14

    created: list[bpy.types.Object] = []
    fluid_mat = build_organic_material(
        "GastricAcid",
        color_hex="#F7A821",
        roughness=0.08,
        sss=0.35,
        alpha=0.86,
        emission_hex="#FF9E18",
        emission_strength=1.55,
        bump_strength=0.12,
        coat=0.95,
    )
    fluid = add_sphere("GastricFluidPool", Vector((cx, cy, fluid_z - rz * 0.30)), radius=1.0, mat=fluid_mat, segments=32)
    fluid.scale = (rx, ry, rz)
    bpy.ops.object.transform_apply(scale=True)
    bm = bmesh.new()
    bm.from_mesh(fluid.data)
    top_z = fluid_z
    for v in bm.verts:
        if v.co.z + fluid.location.z > top_z:
            v.co.z = (top_z - fluid.location.z) + math.sin(v.co.x * 16.0) * 0.012
    bm.to_mesh(fluid.data)
    bm.free()
    created.append(fluid)

    # Warm amber inner glow light illuminating the hollow pink stomach wall!
    pl_data = bpy.data.lights.new(name="AcidGlowLight", type="POINT")
    pl_data.energy = 6.5
    pl_data.color = hex_to_rgba("#FFB840")[:3]
    pl_data.shadow_soft_size = 0.18
    pl_obj = bpy.data.objects.new(name="AcidGlowLight", object_data=pl_data)
    pl_obj.location = Vector((cx, cy - ry * 0.65, fluid_z + rz * 0.65))
    bpy.context.scene.collection.objects.link(pl_obj)
    created.append(pl_obj)

    # Acid micro-bubbles rising inside the cutaway cavity
    rng = random.Random(42)
    bub_mat = build_organic_material(
        "AcidBubble",
        color_hex="#FFE28A",
        roughness=0.05,
        sss=0.20,
        alpha=0.78,
        emission_hex="#FFD25A",
        emission_strength=2.0,
        bump_strength=0.0,
        coat=1.0,
    )
    for k in range(12):
        bx = cx + rng.uniform(-rx * 0.58, rx * 0.58)
        by = cy + rng.uniform(-ry * 0.35, ry * 0.25)
        bz = fluid_z + rng.uniform(-0.02, sz.z * 0.14)
        br = rng.uniform(0.012, 0.032)
        created.append(add_sphere(f"AcidBubble_{k}", Vector((bx, by, bz)), br, bub_mat, segments=14))

    if with_gum:
        gum_mat = build_organic_material(
            "ChewedGum",
            color_hex="#FF4FA3",
            roughness=0.18,
            sss=0.45,
            alpha=1.0,
            emission_hex="#FF3C98",
            emission_strength=0.35,
            bump_strength=0.18,
            coat=0.85,
        )
        gum = add_sphere("GumWad", Vector((cx - sz.x * 0.06, cy - ry * 0.15, fluid_z + 0.04)), sz.x * 0.125, gum_mat, segments=28)
        gum.scale = (1.25, 0.92, 0.85)
        created.append(gum)

    return created


def closest_joint_point(obj_a: bpy.types.Object, obj_b: bpy.types.Object) -> tuple[Vector, Vector]:
    """Find the exact midpoint and bone separation axis between two adjacent real bones."""
    mat_a, mat_b = obj_a.matrix_world, obj_b.matrix_world
    verts_a = [mat_a @ v.co for v in obj_a.data.vertices]
    verts_b = [mat_b @ v.co for v in obj_b.data.vertices]
    # Subsample deterministically for speed on large meshes
    step_a = max(1, len(verts_a) // 350)
    step_b = max(1, len(verts_b) // 350)
    va = verts_a[::step_a]
    vb = verts_b[::step_b]

    best_d = 1e9
    best_a = va[0]
    best_b = vb[0]
    for p in va:
        for q in vb:
            d = (p - q).length_squared
            if d < best_d:
                best_d = d
                best_a = p
                best_b = q
    center_a = sum(verts_a, Vector((0, 0, 0))) / len(verts_a)
    center_b = sum(verts_b, Vector((0, 0, 0))) / len(verts_b)
    axis = (center_b - center_a).normalized()
    return (best_a + best_b) * 0.5, axis


def add_cavitation_bubble(obj_a: bpy.types.Object, obj_b: bpy.types.Object, radius: float) -> tuple[list[bpy.types.Object], Vector, Vector]:
    mid, axis = closest_joint_point(obj_a, obj_b)
    created: list[bpy.types.Object] = []

    # Sleek translucent Fresnel-edged synovial fluid capsule (shadow-free for fast Cycles!)
    syn_mat = bpy.data.materials.new(name="SynovialCapsule")
    syn_mat.use_nodes = True
    nt = syn_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = hex_to_rgba("#52CCFF", 1.0)
    emit.inputs["Strength"].default_value = 1.65
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.25
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lw.outputs["Facing"], mix_sh.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    capsule = add_sphere("SynovialHalo", mid, radius * 1.65, syn_mat, segments=28)
    capsule.visible_shadow = False
    capsule.visible_diffuse = False
    created.append(capsule)

    # Crisp glowing white-cyan cavitation gas bubble right inside the joint gap
    bub_mat = build_organic_material(
        "CavitationBubble",
        color_hex="#E6FDFF",
        roughness=0.04,
        sss=0.10,
        alpha=0.96,
        emission_hex="#7CF2FF",
        emission_strength=4.2,
        bump_strength=0.0,
        coat=1.0,
    )
    bubble = add_sphere("CavitationCore", mid, radius * 0.85, bub_mat, segments=28)
    created.append(bubble)

    # Real icy cyan point light casting reflections straight onto the metacarpal & phalanx bone heads!
    pl_data = bpy.data.lights.new(name="CavitationGlowLight", type="POINT")
    pl_data.energy = 1.65
    pl_data.color = hex_to_rgba("#7CEEFF")[:3]
    pl_data.shadow_soft_size = radius * 0.8
    pl_obj = bpy.data.objects.new(name="CavitationGlowLight", object_data=pl_data)
    pl_obj.location = mid + Vector((0.0, -radius * 0.55, 0.0))
    bpy.context.scene.collection.objects.link(pl_obj)
    created.append(pl_obj)

    # Sleek thin shockwave ring around bubble (tightly framed so it won't clip adjacent bones)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=radius * 1.08,
        minor_radius=radius * 0.036,
        location=mid,
    )
    ring = bpy.context.active_object
    ring.name = "CavitationRing"
    ring.rotation_euler = axis.to_track_quat("Z", "Y").to_euler()
    ring_mat = build_organic_material(
        "ShockRing",
        color_hex="#A8F8FF",
        roughness=0.08,
        sss=0.0,
        alpha=0.82,
        emission_hex="#68EEFF",
        emission_strength=2.8,
        bump_strength=0.0,
        coat=0.9,
    )
    ring.data.materials.append(ring_mat)
    ring.visible_shadow = False
    created.append(ring)
    return created, mid, axis


def add_signal_filament(start: Vector, end: Vector, color_hex: str = "#FFE066", radius: float = 0.028) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []
    mid = (start + end) * 0.5 + Vector((0.0, -0.18, 0.08))
    curve_data = bpy.data.curves.new("NerveSignalCurve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = radius
    curve_data.bevel_resolution = 6
    spline = curve_data.splines.new("BEZIER")
    spline.bezier_points.add(2)
    for i, pt in enumerate([start, mid, end]):
        bp = spline.bezier_points[i]
        bp.co = pt
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"
    obj = bpy.data.objects.new("NerveFilament", curve_data)
    bpy.context.scene.collection.objects.link(obj)
    mat = build_organic_material(
        "SignalGlow",
        color_hex=color_hex,
        roughness=0.1,
        sss=0.0,
        alpha=0.92,
        emission_hex=color_hex,
        emission_strength=4.2,
        bump_strength=0.0,
        coat=0.8,
    )
    obj.data.materials.append(mat)
    created.append(obj)

    for k, t in enumerate([0.0, 0.35, 0.70, 1.0]):
        p = ((1 - t) ** 2) * start + 2 * (1 - t) * t * mid + (t ** 2) * end
        created.append(add_sphere(f"SignalNode_{k}", p, radius * (2.6 if k in (0, 3) else 1.8), mat, segments=18))
    return created


def build_skin_follicle_scene() -> tuple[list[bpy.types.Object], Vector, float, bpy.types.Object]:
    """Clean procedural 3D cross-section of skin dermis, hair follicle, and arrector pili muscle."""
    objs: list[bpy.types.Object] = []

    def add_layer(name: str, z_center: float, height: float, color_hex: str, roughness: float, sss: float) -> bpy.types.Object:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, z_center))
        o = bpy.context.active_object
        o.name = name
        o.scale = (2.4, 1.6, height)
        bpy.ops.object.transform_apply(scale=True)
        bev = o.modifiers.new("Bevel", "BEVEL")
        bev.width = 0.03
        bev.segments = 2
        o.data.materials.append(build_organic_material(name + "Mat", color_hex, roughness=roughness, sss=sss, bump_strength=0.09))
        objs.append(o)
        return o

    add_layer("FatLayer", -0.68, 0.62, "#E3B85A", roughness=0.36, sss=0.28)
    add_layer("DermisLayer", -0.02, 0.74, "#D06B70", roughness=0.30, sss=0.35)
    add_layer("EpidermisLayer", 0.44, 0.18, "#E7B49A", roughness=0.32, sss=0.30)

    # Raised goosebump dome
    bump_mat = build_organic_material("GoosebumpDomeMat", "#EBB89D", roughness=0.28, sss=0.34, bump_strength=0.06)
    dome = add_sphere("GoosebumpDome", Vector((0.0, -0.04, 0.49)), 0.34, bump_mat, segments=28)
    dome.scale = (1.15, 1.15, 0.52)
    objs.append(dome)

    # Hair shaft inside follicle bulb (tilted upright for goosebumps!)
    curve = bpy.data.curves.new("HairShaftCurve", type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.055
    curve.bevel_resolution = 8
    sp = curve.splines.new("BEZIER")
    sp.bezier_points.add(2)
    pts = [Vector((-0.10, -0.04, -0.52)), Vector((0.0, -0.04, 0.35)), Vector((0.20, -0.04, 1.38))]
    for i, pt in enumerate(pts):
        sp.bezier_points[i].co = pt
        sp.bezier_points[i].handle_left_type = "AUTO"
        sp.bezier_points[i].handle_right_type = "AUTO"
    hair = bpy.data.objects.new("HairShaft", curve)
    bpy.context.scene.collection.objects.link(hair)
    hair.data.materials.append(build_organic_material("HairMat", "#2A201D", roughness=0.22, sss=0.05, coat=0.75, bump_strength=0.04))
    objs.append(hair)

    # Follicle bulb
    bulb_mat = build_organic_material("FollicleBulbMat", "#F2D5C4", roughness=0.28, sss=0.30)
    bulb = add_sphere("FollicleBulb", Vector((-0.11, -0.04, -0.52)), 0.14, bulb_mat, segments=20)
    bulb.scale = (1.0, 1.0, 1.35)
    objs.append(bulb)

    # Arrector pili muscle band (glowing warm coral-red hero structure!)
    m_curve = bpy.data.curves.new("ArrectorPiliCurve", type="CURVE")
    m_curve.dimensions = "3D"
    m_curve.bevel_depth = 0.068
    m_curve.bevel_resolution = 6
    msp = m_curve.splines.new("BEZIER")
    msp.bezier_points.add(1)
    msp.bezier_points[0].co = Vector((-0.05, -0.10, -0.32))
    msp.bezier_points[1].co = Vector((0.72, -0.10, 0.34))
    for bp in msp.bezier_points:
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"
    muscle = bpy.data.objects.new("ArrectorPili", m_curve)
    bpy.context.scene.collection.objects.link(muscle)
    muscle.data.materials.append(
        build_organic_material(
            "ArrectorPiliMat",
            "#FF4E50",
            roughness=0.22,
            sss=0.32,
            emission_hex="#FF5A3C",
            emission_strength=1.15,
            coat=0.65,
        )
    )
    objs.append(muscle)

    return objs, Vector((0.0, 0.0, 0.15)), 1.65, hair


def shot_presets(num_scenes: int) -> list[dict]:
    """6-shot Zack D. Films camera grammar (azimuth deg, elev deg, dist mult, cutaway, accent_scale)."""
    base = [
        {"name": "establishing", "az": -18.0, "el": 10.0, "dist": 3.55, "cutaway": False, "accent_scale": 0.65, "pull": 0.0},
        {"name": "medium_cutaway", "az": -10.0, "el": 8.0, "dist": 3.10, "cutaway": True, "accent_scale": 1.0, "pull": 0.030},
        {"name": "macro_twist", "az": 10.0, "el": 6.0, "dist": 2.45, "cutaway": True, "accent_scale": 1.38, "pull": 0.060},
        {"name": "interior_track", "az": -26.0, "el": 2.0, "dist": 2.95, "cutaway": True, "accent_scale": 1.25, "pull": 0.050},
        {"name": "wide_overview", "az": 20.0, "el": 14.0, "dist": 3.90, "cutaway": False, "accent_scale": 0.85, "pull": 0.015},
        {"name": "tight_payoff", "az": 22.0, "el": 5.0, "dist": 2.65, "cutaway": True, "accent_scale": 1.15, "pull": 0.035},
    ]
    return [base[i % len(base)] for i in range(num_scenes)]


def configure_cycles(scene: bpy.types.Scene, width: int, height: int, samples: int) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.use_denoising = False  # Ubuntu apt Blender 4.0.2 lacks OIDN; post FFmpeg hqdn3d smooths cleanly
    scene.cycles.filter_width = 1.65
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 3
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.sample_clamp_indirect = 4.0

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False

    # Modern filmic / AgX highlight roll-off
    if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items]:
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            pass
    else:
        scene.view_settings.view_transform = "Filmic"
        try:
            scene.view_settings.look = "Medium High Contrast"
        except Exception:
            pass
    scene.view_settings.exposure = 0.15


def main() -> int:
    args = parse_args()
    catalog = json.loads(CATALOG_FILE.read_text(encoding="utf-8"))
    topic_cfg = catalog.get("topics", {}).get(args.topic_id)
    if not topic_cfg:
        print(f"[blender] No catalog entry for topic '{args.topic_id}'", file=sys.stderr)
        return 2

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = catalog["_meta"]["base_url"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, args.width, args.height, args.samples)
    build_studio_world()

    all_objs: list[bpy.types.Object] = []
    part_map: dict[str, bpy.types.Object] = {}
    cutaway_objs: list[bpy.types.Object] = []
    accent_objs: list[bpy.types.Object] = []
    hero_hair: bpy.types.Object | None = None
    joint_pair_objs: tuple[bpy.types.Object, bpy.types.Object] | None = None
    joint_axis = Vector((0, 0, 1))
    joint_orig_loc_b = Vector((0, 0, 0))
    joint_mid: Vector | None = None
    gum_obj: bpy.types.Object | None = None
    cav_core: bpy.types.Object | None = None
    cav_ring: bpy.types.Object | None = None

    if topic_cfg.get("procedural") == "skin_follicle":
        all_objs, focus_center, radius, hero_hair = build_skin_follicle_scene()
        full_center = focus_center.copy()
        full_radius = radius
    else:
        for p in topic_cfg["parts"]:
            fma = p["fma"]
            stl_path = download_stl(fma, base_url)
            obj = import_stl_object(stl_path, name=f"{fma}_{p['name'].replace(' ', '_')}")
            obj.scale = (MM_TO_SCENE, MM_TO_SCENE, MM_TO_SCENE)
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            polish_mesh(obj, is_hero=(p.get("role") == "hero"))
            mat = build_organic_material(
                name=f"Mat_{fma}",
                color_hex=p.get("color", "#C95A5E"),
                roughness=float(p.get("roughness", 0.30)),
                sss=float(p.get("sss", 0.28)),
                alpha=float(p.get("alpha", 1.0)),
                coat=0.55 if p.get("role") == "hero" else 0.35,
                bump_strength=0.042 if p.get("role") == "hero" else 0.028,
            )
            obj.data.materials.append(mat)
            all_objs.append(obj)
            part_map[fma] = obj

        # Recenter entire assembly around origin while keeping EXACT anatomical relations
        mn_all, mx_all = world_bounds(all_objs)
        offset = (mn_all + mx_all) * 0.5
        for o in all_objs:
            o.location -= offset
        bpy.context.view_layer.update()

        mn_all, mx_all = world_bounds(all_objs)
        full_center = (mn_all + mx_all) * 0.5
        full_radius = max((mx_all - mn_all).length * 0.5, 0.5)

        focus_list = [part_map[f] for f in topic_cfg.get("focus_parts", []) if f in part_map] or all_objs
        f_mn, f_mx = world_bounds(focus_list)
        focus_center = (f_mn + f_mx) * 0.5
        radius = max((f_mx - f_mn).length * 0.5, 0.4)

        cap_mat = build_cut_cap_material()
        for fma in topic_cfg.get("cutaway_parts", []):
            if fma in part_map:
                apply_boolean_cutaway(
                    part_map[fma],
                    axis=topic_cfg.get("cutaway_axis", "Y"),
                    side=topic_cfg.get("cutaway_side", "min"),
                    ratio=float(topic_cfg.get("cutaway_ratio", 0.44)),
                    cap_mat=cap_mat,
                )
                cutaway_objs.append(part_map[fma])

        accent = topic_cfg.get("accent", "")
        if accent in ("gastric_fluid", "gum_wad") and "FMA7148" in part_map:
            acc = add_gastric_fluid(part_map["FMA7148"], with_gum=(accent == "gum_wad"))
            accent_objs.extend(acc)
            for o in acc:
                if o.name == "GumWad":
                    gum_obj = o
        elif accent == "cavitation_bubble":
            jp = topic_cfg.get("joint_pair", [])
            if len(jp) == 2 and jp[0] in part_map and jp[1] in part_map:
                oa, ob = part_map[jp[0]], part_map[jp[1]]
                joint_pair_objs = (oa, ob)
                joint_orig_loc_b = ob.location.copy()
                acc, mid, axis = add_cavitation_bubble(oa, ob, radius=radius * 0.14)
                accent_objs.extend(acc)
                joint_mid = mid
                joint_axis = axis
                focus_center = mid  # lock camera squarely on the knuckle joint cavity!
                radius = radius * 0.62
                for o in acc:
                    if o.name == "CavitationCore":
                        cav_core = o
                    elif o.name == "CavitationRing":
                        cav_ring = o
        elif accent == "diaphragm_spasm" and "FMA13295" in part_map and "FMA7394" in part_map:
            d_mn, d_mx = world_bounds([part_map["FMA13295"]])
            t_mn, t_mx = world_bounds([part_map["FMA7394"]])
            accent_objs.extend(
                add_signal_filament(
                    Vector(((t_mn.x + t_mx.x) * 0.5, (t_mn.y + t_mx.y) * 0.5, t_mx.z)),
                    Vector(((d_mn.x + d_mx.x) * 0.5, (d_mn.y + d_mx.y) * 0.5, d_mx.z)),
                    color_hex="#6AE8FF",
                    radius=0.055,
                )
            )
            ring_mat = build_organic_material(
                "SpasmRing",
                "#FF9442",
                roughness=0.14,
                sss=0.1,
                alpha=0.82,
                emission_hex="#FF7A26",
                emission_strength=2.8,
            )
            bpy.ops.mesh.primitive_torus_add(
                major_radius=(d_mx.x - d_mn.x) * 0.42,
                minor_radius=0.045,
                location=Vector(((d_mn.x + d_mx.x) * 0.5, (d_mn.y + d_mx.y) * 0.5, d_mn.z + (d_mx.z - d_mn.z) * 0.35)),
            )
            sp = bpy.context.active_object
            sp.data.materials.append(ring_mat)
            accent_objs.append(sp)
        elif accent in ("nerve_pulse", "memory_spark"):
            fp = topic_cfg.get("focus_parts", [])
            if len(fp) >= 2 and fp[0] in part_map and fp[-1] in part_map:
                a_mn, a_mx = world_bounds([part_map[fp[-1]]])
                b_mn, b_mx = world_bounds([part_map[fp[0]]])
                col = "#7CE8FF" if accent == "nerve_pulse" else "#FFC845"
                accent_objs.extend(add_signal_filament((a_mn + a_mx) * 0.5, (b_mn + b_mx) * 0.5, color_hex=col, radius=0.028))

    # Vertical Shorts safe zone: shift target slightly down so hero organ sits ABOVE yellow captions
    base_target = focus_center - Vector((0.0, 0.0, radius * 0.16))
    setup_studio_lights(full_center, max(full_radius, radius))
    cam, cam_target = create_camera(base_target)

    presets = shot_presets(args.num_scenes)
    selected_indices = (
        [int(x) for x in args.scenes.split(",") if x.strip().isdigit()]
        if args.scenes.strip()
        else list(range(args.num_scenes))
    )

    for idx in selected_indices:
        if idx < 0 or idx >= len(presets):
            continue
        pr = presets[idx]

        # Toggle intact organ vs guaranteed-open hollow cutaway variant per shot
        for cobj in cutaway_objs:
            var_name = cobj.get("cutaway_variant")
            var_obj = bpy.data.objects.get(var_name) if var_name else None
            show_cut = bool(pr["cutaway"])
            cobj.hide_render = show_cut
            cobj.hide_viewport = show_cut
            if var_obj is not None:
                var_obj.hide_render = not show_cut
                var_obj.hide_viewport = not show_cut

        # Accent states (fluid/bubbles visible on cutaway or always on joints/nerves)
        for ao in accent_objs:
            if topic_cfg.get("accent") in ("gastric_fluid", "gum_wad"):
                ao.hide_render = not pr["cutaway"]
            else:
                ao.hide_render = False

        if gum_obj is not None and "FMA7131" in part_map and "FMA7148" in part_map:
            if idx == 0:
                # Entering esophagus!
                e_mn, e_mx = world_bounds([part_map["FMA7131"]])
                gum_obj.location = Vector(((e_mn.x + e_mx.x) * 0.5, e_mn.y - 0.02, e_mn.z + (e_mx.z - e_mn.z) * 0.55))
                gum_obj.hide_render = False
            elif idx in (1, 2):
                s_mn, s_mx = world_bounds([part_map["FMA7148"]])
                gum_obj.location = Vector(((s_mn.x + s_mx.x) * 0.5 - 0.05, (s_mn.y + s_mx.y) * 0.5 - 0.08, s_mn.z + (s_mx.z - s_mn.z) * 0.39))
            elif idx >= 3 and "FMA7206" in part_map:
                d_mn, d_mx = world_bounds([part_map["FMA7206"]])
                gum_obj.location = (d_mn + d_mx) * 0.5 + Vector((0, -0.10, 0))
                gum_obj.hide_render = False

        # Knuckle joint traction + bubble expansion choreography!
        if joint_pair_objs is not None:
            _, ob = joint_pair_objs
            ob.location = joint_orig_loc_b + joint_axis * pr["pull"]
            if cav_core is not None:
                sc = pr["accent_scale"]
                cav_core.scale = (sc, sc, sc)
            if cav_ring is not None:
                rs = pr["accent_scale"] * 1.05
                cav_ring.scale = (rs, rs, rs)

        # Goosebumps hair straightening choreography
        if hero_hair is not None:
            tilt = -0.18 if idx in (0, 4) else 0.10
            hero_hair.rotation_euler = (0.0, tilt, 0.0)

        # Frame camera cleanly (use full assembly bounds on wide_overview!)
        use_center = (full_center - Vector((0, 0, full_radius * 0.14))) if pr["name"] == "wide_overview" else base_target
        use_radius = full_radius if pr["name"] == "wide_overview" else radius

        frames = max(1, args.frames_per_scene)
        for f in range(frames):
            t = 0.5 if frames == 1 else f / (frames - 1)
            az = math.radians(pr["az"] + (t - 0.5) * 14.0)
            el = math.radians(pr["el"] + (t - 0.5) * 4.0)
            dist = use_radius * pr["dist"] * (1.06 - 0.12 * t)
            # BodyParts3D front faces -Y!
            cam_x = use_center.x + dist * math.sin(az) * math.cos(el)
            cam_y = use_center.y - dist * math.cos(az) * math.cos(el)
            cam_z = use_center.z + dist * math.sin(el)
            cam.location = Vector((cam_x, cam_y, cam_z))
            cam_target.location = use_center

            # Macro shallow depth of field bokeh
            cam.data.dof.use_dof = True
            cam.data.dof.focus_distance = (cam.location - focus_center).length
            cam.data.dof.aperture_fstop = 4.0 if pr["name"] == "macro_twist" else 6.4

            if frames == 1:
                out_file = out_dir / f"scene_{idx:02d}.png"
            else:
                seq_dir = out_dir / f"scene_{idx:02d}_frames"
                seq_dir.mkdir(parents=True, exist_ok=True)
                out_file = seq_dir / f"frame_{f:04d}.png"

            scene.render.filepath = str(out_file)
            bpy.ops.render.render(write_still=True)
            print(f"[blender] Rendered {out_file} ({pr['name']})", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
