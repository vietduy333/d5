"""
build_coconut_drink.py
Blender 5.3 Python (bpy) pipeline to procedurally construct, validate,
export (.blend & .glb), and preview-render the "Coconut Drink" 3D asset.

Specs & palette derived from:
  - d:/down/trai dua/spec/trai dua.txt
  - d:/down/trai dua/ref/anh1.jpg
  - d:/down/trai dua/ref/anh2.jpg
"""

import json
import math
import os
import struct
import sys
import tempfile

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

# ============================================================================
# CONFIGURATION & STANDARD COLOR PALETTE (sRGB HEX)
# ============================================================================
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

BLEND_PATH = os.path.join(OUTPUT_DIR, "coconut_drink.blend")
GLB_PATH = os.path.join(OUTPUT_DIR, "coconut_drink.glb")
TURNAROUND_PATH = os.path.join(OUTPUT_DIR, "preview_turnaround.png")
PREVIEW_34_PATH = os.path.join(OUTPUT_DIR, "preview_3_4.png")

COLORS_HEX = {
    "Coconut_Shell": "#68A832",
    "Coconut_CutRim": "#EED192",
    "Coconut_Interior": "#FFFFFF",
    "Drinking_Straw": "#E05342",
    "Umbrella_Canopy": "#F1D45D",
    "Umbrella_Stick": "#9C7248",
}

MATERIAL_NAMES = {
    "Coconut_Shell": "M_Coconut_Shell",
    "Coconut_CutRim": "M_Coconut_CutRim",
    "Coconut_Interior": "M_Coconut_Interior",
    "Drinking_Straw": "M_Drinking_Straw",
    "Umbrella_Canopy": "M_Umbrella_Canopy",
    "Umbrella_Stick": "M_Umbrella_Stick",
}

# Parametric dimensions (1 unit = 1 meter, Z-Up in Blender -> +Y Up in glTF)
# Target total bbox: Width (X) ~1.15m, Depth (Y) ~1.00m, Height (Z) ~1.35m
SHELL_R_EQ = 0.492          # Horizontal radius (~0.984m diameter -> ~1.00m depth)
SHELL_H_HALF = 0.475        # Half-height (plump coconut body ~0.93m tall)
SHELL_Z_CENTER = 0.475

# Rim / Mouth angles from bottom pole (phi = 0 at bottom, phi = pi at top)
PHI_RIM_BASE = 2.26         # Average lower wave start (~129 deg, matches ref height)
PHI_RIM_AMP = 0.068         # Soft rounded scallop amplitude
NUM_WAVES = 10              # 10 broad rounded wavy scallops matching anh1/anh2
PHI_SHELL_TOP = 2.50        # Where outer green shell turns inward under the cut rim
RIM_CLEARANCE = 0.003       # +3mm offset above green shell to prevent Z-fighting
RIM_THICKNESS = 0.028       # >= 0.025m solid cut rim thickness
MOUTH_INNER_R = 0.195       # Inner circular white mouth opening radius
MOUTH_TOP_Z = 0.928         # Top height of the cream cut rim (before ~13mm grounding shift)

INTERIOR_FLOOR_Z = 0.645    # Moderately deep white interior bowl (bright & clean)
INTERIOR_WALL_THICK = 0.028 # Backing shell thickness of interior cup


# ============================================================================
# COLOR & MATERIAL UTILITIES
# ============================================================================
def srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str):
    h = hex_str.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return (
        srgb_channel_to_linear(r),
        srgb_channel_to_linear(g),
        srgb_channel_to_linear(b),
        1.0,
    )


def create_stylized_material(name: str, hex_color: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    # Blender 5.3 materials have node trees enabled by default; check safely
    if not mat.node_tree:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)

    rgba = hex_to_linear_rgba(hex_color)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.92
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.05
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = 0.05

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat.diffuse_color = rgba
    return mat


# ============================================================================
# SHARED SHELL SURFACE EQUATION
# ============================================================================
def eval_shell_surface(theta: float, phi: float) -> Vector:
    """Evaluate a point on the outer coconut shell surface.
    phi in [0, pi]: 0 = bottom pole, pi/2 = equator, pi = top pole.
    Includes subtle 3-lobe contour & gentle central dimple at the bottom
    (matching anh2.jpg bottom & silhouette views).
    """
    sin_p = math.sin(phi)
    cos_p = math.cos(phi)

    # Full, slightly plump cartoon coconut contour
    r = SHELL_R_EQ * sin_p * (1.0 + 0.022 * math.sin(2.0 * phi - 0.25))
    z = SHELL_Z_CENTER - SHELL_H_HALF * cos_p

    # Subtle bottom flattening + 3-lobe organic indentation near bottom
    if phi < 0.85:
        t = 1.0 - (phi / 0.85)
        w = t * t * (3.0 - 2.0 * t)  # smoothstep
        # Gentle central concave dimple (matches bottom view of anh2.jpg)
        dimple = 0.018 * math.exp(-((phi / 0.26) ** 2))
        # Subtle 3-lobe ripple around bottom ring (peaks near phi ~ 0.38)
        lobe_env = math.sin(min(phi / 0.85, 1.0) * math.pi)
        lobe_wave = math.cos(3.0 * theta - math.pi / 2.0)
        z += dimple + 0.008 * lobe_env * lobe_wave
        r *= 1.0 - 0.016 * lobe_env * lobe_wave * w

    x = r * math.cos(theta)
    y = r * math.sin(theta)
    return Vector((x, y, z))


def eval_shell_normal(theta: float, phi: float) -> Vector:
    """Numerical outward unit normal on the outer coconut shell surface."""
    eps = 1e-4
    p0 = eval_shell_surface(theta, phi)
    pt = eval_shell_surface(theta + eps, phi) - p0
    pp = eval_shell_surface(theta, phi + eps) - p0
    # At theta increasing (CCW around +Z) and phi increasing (upward from bottom),
    # pt x pp points outward!
    n = pt.cross(pp)
    if n.length < 1e-9:
        return Vector((0.0, 0.0, -1.0 if phi < 0.5 else 1.0))
    return n.normalized()


# ============================================================================
# MESH BUILDERS (ALL WATERTIGHT / MANIFOLD, NO N-GONS ON CURVED SURFACES)
# ============================================================================
def finalize_bmesh_object(
    bm: bmesh.types.BMesh,
    name: str,
    collection: bpy.types.Collection,
    material: bpy.types.Material,
    parent: bpy.types.Object = None,
) -> bpy.types.Object:
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.data.materials.append(material)
    if parent is not None:
        obj.parent = parent
    return obj


def build_coconut_shell(collection, mat, parent) -> bpy.types.Object:
    """Closed manifold green coconut shell with subtle 3-lobe flattened bottom
    and recessed inner cavity underneath the cut rim/interior."""
    bm = bmesh.new()
    n_seg = 40
    # Smooth, dense outer meridian rings from near-bottom pole to PHI_SHELL_TOP
    outer_phis = [
        0.08, 0.18, 0.30, 0.44, 0.60, 0.78, 0.96, 1.14,
        1.32, 1.50, 1.68, 1.86, 2.04, 2.20, 2.36, PHI_SHELL_TOP,
    ]

    # Bottom outer pole
    v_bot_out = bm.verts.new(eval_shell_surface(0.0, 0.0))

    outer_rings = []
    for phi in outer_phis:
        ring = []
        for i in range(n_seg):
            theta = 2.0 * math.pi * i / n_seg
            ring.append(bm.verts.new(eval_shell_surface(theta, phi)))
        outer_rings.append(ring)

    # Inner closed cavity of shell (recessed inward below cut rim & outside interior cup)
    inner_profile = [
        (0.240, 0.855),
        (0.225, 0.670),
        (0.145, 0.560),
    ]
    inner_rings = []
    for rad, z_val in inner_profile:
        ring = []
        for i in range(n_seg):
            theta = 2.0 * math.pi * i / n_seg
            ring.append(bm.verts.new((rad * math.cos(theta), rad * math.sin(theta), z_val)))
        inner_rings.append(ring)

    v_bot_in = bm.verts.new((0.0, 0.0, 0.545))

    # Build bottom fan (triangles at pole, smooth ring around it)
    first_ring = outer_rings[0]
    for i in range(n_seg):
        j = (i + 1) % n_seg
        f = bm.faces.new((v_bot_out, first_ring[j], first_ring[i]))
        f.smooth = True

    # Build outer + inner continuous quad strips
    all_rings = outer_rings + inner_rings
    for r_idx in range(len(all_rings) - 1):
        r0 = all_rings[r_idx]
        r1 = all_rings[r_idx + 1]
        for i in range(n_seg):
            j = (i + 1) % n_seg
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.smooth = True

    # Close inner cavity bottom pole
    last_in = inner_rings[-1]
    for i in range(n_seg):
        j = (i + 1) % n_seg
        f = bm.faces.new((last_in[i], last_in[j], v_bot_in))
        f.smooth = True

    return finalize_bmesh_object(bm, "Coconut_Shell", collection, mat, parent)


def build_coconut_cut_rim(collection, mat, parent) -> bpy.types.Object:
    """Closed manifold wavy cream-tan cut rim (10 smooth rounded scallops),
    raised +0.003m above the green coconut shell with >= 0.025m physical thickness
    and soft bevels."""
    bm = bmesh.new()
    # 80 radial segments = 10 waves * 8 segments/wave -> buttery-smooth rounded lobes!
    n_seg = 80

    rings = [[] for _ in range(7)]
    for i in range(n_seg):
        theta = 2.0 * math.pi * i / n_seg
        # Soft plump rounded scallop curve (slightly rounder crests & gentle valleys like anh1/anh2)
        wave = math.sin(NUM_WAVES * theta)
        phi_wave = PHI_RIM_BASE + PHI_RIM_AMP * wave

        # 0: Lower outer wavy edge seated cleanly +0.003m proud of green shell (no Z-fighting)
        p_shell_0 = eval_shell_surface(theta, phi_wave)
        n_shell_0 = eval_shell_normal(theta, phi_wave)
        p0 = p_shell_0 + n_shell_0 * RIM_CLEARANCE

        # 1: Soft beveled outer wavy step (+0.011m outward so rim reads cleanly without bulkiness)
        p_shell_1 = eval_shell_surface(theta, phi_wave + 0.028)
        n_shell_1 = eval_shell_normal(theta, phi_wave + 0.028)
        p1 = p_shell_1 + n_shell_1 * (RIM_CLEARANCE + 0.011)

        # 2: Upper rounded shoulder hugging shell smoothly toward top cut plane
        phi_mid = 0.55 * phi_wave + 0.45 * 2.58
        p_shell_2 = eval_shell_surface(theta, phi_mid)
        n_shell_2 = eval_shell_normal(theta, phi_mid)
        p2 = p_shell_2 + n_shell_2 * (RIM_CLEARANCE + 0.015)

        # 3: Top cut plateau outer bevel edge
        r3 = 0.258
        p3 = Vector((r3 * math.cos(theta), r3 * math.sin(theta), MOUTH_TOP_Z))

        # 4: Top cut plateau inner bevel edge
        r4 = MOUTH_INNER_R + 0.014
        p4 = Vector((r4 * math.cos(theta), r4 * math.sin(theta), MOUTH_TOP_Z))

        # 5: Inner circular mouth vertical lip (overlaps cleanly ABOVE interior outer edge)
        p5 = Vector((MOUTH_INNER_R * math.cos(theta), MOUTH_INNER_R * math.sin(theta), MOUTH_TOP_Z - 0.016))

        # 6: Inner lower return closing the solid >=0.028m rim cap safely above green shell
        r6 = MOUTH_INNER_R + 0.016
        z6 = MOUTH_TOP_Z - 0.058
        p6 = Vector((r6 * math.cos(theta), r6 * math.sin(theta), z6))

        pts = [p0, p1, p2, p3, p4, p5, p6]
        for k, pt in enumerate(pts):
            rings[k].append(bm.verts.new(pt))

    # Connect closed 7-ring torus tube
    sharp_ring_indices = {0, 3, 4}
    for k in range(7):
        k_next = (k + 1) % 7
        r_a = rings[k]
        r_b = rings[k_next]
        for i in range(n_seg):
            j = (i + 1) % n_seg
            f = bm.faces.new((r_a[i], r_a[j], r_b[j], r_b[i]))
            f.smooth = True

    bm.edges.ensure_lookup_table()
    # Mark subtle hard edges along the wavy cut edge and mouth lip bevel
    for k in sharp_ring_indices:
        ring = rings[k]
        for i in range(n_seg):
            j = (i + 1) % n_seg
            edge = bm.edges.get((ring[i], ring[j]))
            if edge is not None:
                edge.smooth = False

    return finalize_bmesh_object(bm, "Coconut_CutRim", collection, mat, parent)


def build_coconut_interior(collection, mat, parent) -> bpy.types.Object:
    """Closed manifold pure-white coconut meat interior bowl.
    Recessed cleanly inside Coconut_CutRim (zero jagged intersection) and safely
    spaced from outer green shell (>= 0.04m)."""
    bm = bmesh.new()
    # Match 40 radial segments (exact divisor of 80 on CutRim) for crisp circular lip
    n_seg = 40

    # Inner visible concave white bowl (tucked cleanly INSIDE MOUTH_INNER_R so zero lip overlap!)
    inner_pts = [
        (MOUTH_INNER_R - 0.001, MOUTH_TOP_Z - 0.012),
        (MOUTH_INNER_R - 0.002, MOUTH_TOP_Z - 0.030),
        (0.184, 0.820),
        (0.166, 0.740),
        (0.130, 0.680),
        (0.068, 0.654),
    ]
    # Outer backing wall of the interior cup (nested strictly inside rim & shell cavity)
    outer_pts = [
        (MOUTH_INNER_R + 0.008, MOUTH_TOP_Z - 0.022),
        (0.204, 0.815),
        (0.190, 0.730),
        (0.152, 0.662),
        (0.080, 0.628),
    ]

    v_floor_in = bm.verts.new((0.0, 0.0, INTERIOR_FLOOR_Z))
    v_floor_out = bm.verts.new((0.0, 0.0, INTERIOR_FLOOR_Z - INTERIOR_WALL_THICK))

    # Order rings continuously from inner floor -> mouth lip -> outer wall -> outer floor
    profile = list(reversed(inner_pts)) + outer_pts
    rings = []
    for rad, z_val in profile:
        ring = []
        for i in range(n_seg):
            theta = 2.0 * math.pi * i / n_seg
            ring.append(bm.verts.new((rad * math.cos(theta), rad * math.sin(theta), z_val)))
        rings.append(ring)

    # Cap inner bottom pole
    first_r = rings[0]
    for i in range(n_seg):
        j = (i + 1) % n_seg
        f = bm.faces.new((v_floor_in, first_r[i], first_r[j]))
        f.smooth = True

    # Connect continuous bowl + backing quad strips
    for r_idx in range(len(rings) - 1):
        r0 = rings[r_idx]
        r1 = rings[r_idx + 1]
        for i in range(n_seg):
            j = (i + 1) % n_seg
            f = bm.faces.new((r0[i], r1[i], r1[j], r0[j]))
            f.smooth = True

    # Cap outer bottom pole
    last_r = rings[-1]
    for i in range(n_seg):
        j = (i + 1) % n_seg
        f = bm.faces.new((last_r[i], v_floor_out, last_r[j]))
        f.smooth = True

    return finalize_bmesh_object(bm, "Coconut_Interior", collection, mat, parent)


def build_drinking_straw(collection, mat, parent) -> bpy.types.Object:
    """12-sided smooth L-shaped curved coral-red straw.
    Planted inside Coconut_Interior, leaning front-left (-X, -Y),
    with a genuinely hollow recessed drinking tip (still 100% manifold)."""
    bm = bmesh.new()
    n_sides = 12
    r_outer = 0.0325
    r_inner = 0.0245  # 8mm wall thickness at drinking mouth
    hollow_depth = 0.055

    # Construct smooth L-bend spine from inside white cavity -> elbow -> front-left tip
    # Plane of straw leans slightly forward (-Y) by ~16 degrees from -X axis
    yaw = math.radians(16.0)
    dir_h = Vector((-math.cos(yaw), -math.sin(yaw), 0.0))  # outward front-left
    dir_up = Vector((0.0, 0.0, 1.0))

    # Base inside white interior cavity (above floor Z=0.645, safely inside mouth opening)
    p_base = Vector((-0.055, -0.018, 0.695))
    # Straight rising segment into smooth rounded elbow
    # Local 2D coordinates (u along dir_h, v along Z)
    stem_dir_2d = Vector((0.185, 0.530)).normalized()  # natural left-forward lean matching ref
    tip_dir_2d = Vector((0.935, -0.355)).normalized()  # gentle downward bend like anh1/anh2

    p_bend_start_2d = Vector((0.0, 0.0)) + stem_dir_2d * 0.430
    # Elbow circular arc center: generous soft curve matching anh1/anh2
    bend_radius = 0.140
    n_stem_2d = Vector((stem_dir_2d.y, -stem_dir_2d.x))  # points toward +u, -v
    c_arc = p_bend_start_2d + n_stem_2d * bend_radius

    a_start = math.atan2(p_bend_start_2d.y - c_arc.y, p_bend_start_2d.x - c_arc.x)
    # Target tangent angle = atan2(tip_dir_2d.y, tip_dir_2d.x)
    # Moving clockwise on (u, v) plane: tangent = (sin(a), -cos(a))
    # Wait: check tangent for clockwise angle decreasing from a_start:
    # point(a) = c + R*(cos(a), sin(a)); d/da(-1) = (sin(a), -cos(a))
    # We want (sin(a_end), -cos(a_end)) = tip_dir_2d
    a_end = math.atan2(tip_dir_2d.x, -tip_dir_2d.y)
    # Ensure clockwise sweep (a_end < a_start)
    while a_end > a_start:
        a_end -= 2.0 * math.pi

    spine_2d = []
    # Rising stem samples (5 segments)
    for k in range(5):
        t = k / 5.0
        spine_2d.append(p_bend_start_2d * t)
    # Curved elbow samples (8 segments)
    n_arc = 8
    for k in range(n_arc + 1):
        t = k / n_arc
        a = a_start + (a_end - a_start) * t
        spine_2d.append(c_arc + Vector((math.cos(a), math.sin(a))) * bend_radius)
    # Outward drinking arm samples (4 segments)
    p_arc_end = spine_2d[-1]
    arm_len = 0.255
    for k in range(1, 5):
        t = k / 4.0
        spine_2d.append(p_arc_end + tip_dir_2d * (arm_len * t))

    # Convert 2D spine to 3D world coordinates
    spine_3d = [p_base + dir_h * p.x + dir_up * p.y for p in spine_2d]

    # Parallel transport frame along spine
    tangents = []
    for idx in range(len(spine_3d)):
        if idx == 0:
            t_vec = (spine_3d[1] - spine_3d[0]).normalized()
        elif idx == len(spine_3d) - 1:
            t_vec = (spine_3d[-1] - spine_3d[-2]).normalized()
        else:
            t_vec = (spine_3d[idx + 1] - spine_3d[idx - 1]).normalized()
        tangents.append(t_vec)

    # Normal in the plane of the straw, binormal perpendicular to plane
    binormal = dir_h.cross(dir_up).normalized()

    def make_ring(center: Vector, tangent: Vector, radius: float):
        normal = binormal.cross(tangent).normalized()
        ring = []
        for i in range(n_sides):
            ang = 2.0 * math.pi * i / n_sides
            offset = (normal * math.cos(ang) + binormal * math.sin(ang)) * radius
            ring.append(bm.verts.new(center + offset))
        return ring

    outer_rings = [make_ring(p, t, r_outer) for p, t in zip(spine_3d, tangents)]

    # Hollow tip rings at the drinking end (smooth rim bevel + inner recess + closed inner cap)
    p_end = spine_3d[-1]
    t_end = tangents[-1]
    ring_lip_mid = make_ring(p_end + t_end * 0.002, t_end, 0.5 * (r_outer + r_inner))
    ring_inner_mouth = make_ring(p_end - t_end * 0.001, t_end, r_inner)
    ring_inner_deep = make_ring(p_end - t_end * hollow_depth, t_end, r_inner * 0.96)

    all_rings = outer_rings + [ring_lip_mid, ring_inner_mouth, ring_inner_deep]

    # Cap submerged bottom end cleanly (quad-friendly fan with center vertex)
    v_bot = bm.verts.new(spine_3d[0])
    for i in range(n_sides):
        j = (i + 1) % n_sides
        f = bm.faces.new((v_bot, outer_rings[0][j], outer_rings[0][i]))
        f.smooth = True

    # Connect tube rings
    for r_idx in range(len(all_rings) - 1):
        r0 = all_rings[r_idx]
        r1 = all_rings[r_idx + 1]
        for i in range(n_sides):
            j = (i + 1) % n_sides
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.smooth = True

    # Close inner hollow recess bottom
    v_in_cap = bm.verts.new(p_end - t_end * hollow_depth)
    for i in range(n_sides):
        j = (i + 1) % n_sides
        f = bm.faces.new((ring_inner_deep[i], ring_inner_deep[j], v_in_cap))
        f.smooth = True

    return finalize_bmesh_object(bm, "Drinking_Straw", collection, mat, parent)


def get_umbrella_axis():
    """Shared anchor & unit axis for Umbrella_Stick and Umbrella_Canopy."""
    # Planted inside right side of white Coconut_Interior, tilting right (+X) and slightly back (+Y)
    # Cozy height matching anh1/anh2 (canopy sits closely above coconut right shoulder)
    stick_base = Vector((0.048, 0.018, 0.695))
    axis = Vector((0.390, 0.085, 0.917)).normalized()
    # Stick tip reaches Z ~ 1.363m before ~13mm grounding shift -> ~1.350m final
    stick_len = (1.363 - stick_base.z) / axis.z
    apex_t = stick_len - 0.042  # Wooden nub protrudes 4.2cm above canopy peak
    return stick_base, axis, stick_len, apex_t


def build_umbrella_stick(collection, mat, parent) -> bpy.types.Object:
    """8-sided wooden toothpick stick (diameter 0.022m >= 0.018m) with rounded top nub."""
    bm = bmesh.new()
    n_sides = 8
    radius = 0.011  # diameter = 0.022m >= 0.018m

    base, axis, length, _ = get_umbrella_axis()

    # Orthonormal basis around axis
    ref = Vector((0.0, 1.0, 0.0))
    u = axis.cross(ref).normalized()
    v = axis.cross(u).normalized()

    # Stations along stick with gentle rounded nub at top tip
    stations = [
        (0.0, radius),
        (length * 0.45, radius),
        (length - 0.012, radius),
        (length - 0.004, radius * 0.72),
    ]

    rings = []
    for dist, r in stations:
        c = base + axis * dist
        ring = []
        for i in range(n_sides):
            ang = 2.0 * math.pi * i / n_sides
            ring.append(bm.verts.new(c + (u * math.cos(ang) + v * math.sin(ang)) * r))
        rings.append(ring)

    v_bot = bm.verts.new(base)
    v_top = bm.verts.new(base + axis * length)

    for i in range(n_sides):
        j = (i + 1) % n_sides
        f = bm.faces.new((v_bot, rings[0][j], rings[0][i]))
        f.smooth = True

    for r_idx in range(len(rings) - 1):
        r0 = rings[r_idx]
        r1 = rings[r_idx + 1]
        for i in range(n_sides):
            j = (i + 1) % n_sides
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.smooth = True

    for i in range(n_sides):
        j = (i + 1) % n_sides
        f = bm.faces.new((rings[-1][i], rings[-1][j], v_top))
        f.smooth = True

    return finalize_bmesh_object(bm, "Umbrella_Stick", collection, mat, parent)


def build_umbrella_canopy(collection, mat, parent) -> bpy.types.Object:
    """16-pleat folded paper cocktail umbrella canopy.
    Hard-edged radial creases (flat facets along ribs/valleys) and real solid thickness
    >= 0.010m (>= 0.008m requirement), watertight manifold."""
    bm = bmesh.new()
    n_pleats = 16
    n_rad = n_pleats * 2  # 32 alternating rib/valley vertices around perimeter

    base, axis, _, apex_t = get_umbrella_axis()
    apex = base + axis * apex_t

    ref = Vector((0.0, 1.0, 0.0))
    u = axis.cross(ref).normalized()
    v = axis.cross(u).normalized()

    r_canopy = 0.275
    cone_drop = 0.095
    thickness = 0.010  # >= 0.008m solid thickness
    r_inner = 0.009    # snugly wraps stick radius 0.011 (overlapping cleanly inside collar)

    def local_to_world(lx: float, ly: float, lz: float) -> Vector:
        return apex + u * lx + v * ly + axis * lz

    def canopy_ring_verts(frac: float, z_shift: float):
        """Create one radial ring of 32 alternating rib/valley vertices."""
        ring = []
        for i in range(n_rad):
            ang = 2.0 * math.pi * i / n_rad
            is_rib = (i % 2 == 0)
            # Gentle dome profile + accordion pleat wave scaling from apex to outer rim
            pleat_scale = frac
            r_base = r_inner + (r_canopy - r_inner) * frac
            r_mod = r_base * (1.0 if is_rib else (1.0 - 0.055 * pleat_scale))
            # Slightly domed umbrella profile
            z_dome = -cone_drop * (frac ** 1.18)
            z_pleat = (0.011 if is_rib else -0.011) * pleat_scale
            pt = local_to_world(
                r_mod * math.cos(ang),
                r_mod * math.sin(ang),
                z_dome + z_pleat + z_shift,
            )
            ring.append(bm.verts.new(pt))
        return ring

    # Top surface rings (inner apex collar -> mid -> outer rim)
    top_0 = canopy_ring_verts(0.0, 0.0)
    top_1 = canopy_ring_verts(0.50, 0.0)
    top_2 = canopy_ring_verts(1.0, 0.0)

    # Bottom surface rings shifted down by thickness along local -axis (real solidify)
    bot_2 = canopy_ring_verts(1.0, -thickness)
    bot_1 = canopy_ring_verts(0.50, -thickness)
    bot_0 = canopy_ring_verts(0.0, -thickness)

    # Connect top, outer rim wall, bottom, and inner apex collar into a closed manifold torus
    ring_loop = [top_0, top_1, top_2, bot_2, bot_1, bot_0]
    for r_idx in range(len(ring_loop)):
        r0 = ring_loop[r_idx]
        r1 = ring_loop[(r_idx + 1) % len(ring_loop)]
        for i in range(n_rad):
            j = (i + 1) % n_rad
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            # Hard edges along every radial rib/valley fold for crisp pleated paper look!
            f.smooth = False

    # Explicitly mark all edges sharp so glTF & Cycles preserve crisp paper creases
    for e in bm.edges:
        e.smooth = False

    return finalize_bmesh_object(bm, "Umbrella_Canopy", collection, mat, parent)


# ============================================================================
# UV UNWRAPPING & TRANSFORMS
# ============================================================================
def unwrap_clean_uvs(objects):
    """Create clean non-overlapping UVs on each mesh object (zero stretching/bleeding)."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(66.0),
            island_margin=0.02,
            area_weight=0.0,
            correct_aspect=True,
            scale_to_bounds=True,
        )
        bpy.ops.object.mode_set(mode="OBJECT")
        obj.select_set(False)


def ground_and_apply_transforms(root_obj, mesh_objects):
    """Shift all geometry so the exact lowest point of Coconut_Shell rests at Z = 0.000m,
    and ensure all object transforms are identity (Location=0, Rotation=0, Scale=1)."""
    shell_obj = bpy.data.objects["Coconut_Shell"]
    min_z = min((shell_obj.matrix_world @ v.co).z for v in shell_obj.data.vertices)
    if abs(min_z) > 1e-9:
        shift = Vector((0.0, 0.0, -min_z))
        for obj in mesh_objects:
            for v in obj.data.vertices:
                v.co += shift
            obj.data.update()

    # Ensure root and children all have clean identity transforms
    root_obj.location = (0.0, 0.0, 0.0)
    root_obj.rotation_euler = (0.0, 0.0, 0.0)
    root_obj.scale = (1.0, 1.0, 1.0)
    for obj in mesh_objects:
        obj.location = (0.0, 0.0, 0.0)
        obj.rotation_euler = (0.0, 0.0, 0.0)
        obj.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


# ============================================================================
# AUTOMATED VALIDATION (TOPOLOGY, POLYCOUNT, BOUNDS, ANTI-CLIPPING)
# ============================================================================
def build_bvh(obj: bpy.types.Object) -> BVHTree:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


def min_mesh_distance(obj_a: bpy.types.Object, obj_b: bpy.types.Object) -> float:
    """Compute approximate exact minimum Euclidean distance between two meshes
    via bidirectional vertex-to-surface BVH queries."""
    bvh_a = build_bvh(obj_a)
    bvh_b = build_bvh(obj_b)
    d_min = float("inf")
    for v in obj_a.data.vertices:
        p = obj_a.matrix_world @ v.co
        _, _, _, dist = bvh_b.find_nearest(p)
        if dist is not None and dist < d_min:
            d_min = dist
    for v in obj_b.data.vertices:
        p = obj_b.matrix_world @ v.co
        _, _, _, dist = bvh_a.find_nearest(p)
        if dist is not None and dist < d_min:
            d_min = dist
    return d_min


def validate_model(root_obj, mesh_objects) -> dict:
    report = {
        "parts": {},
        "total_tris": 0,
        "bbox_min": None,
        "bbox_max": None,
        "dimensions": None,
        "checks": {},
        "passed": True,
    }

    all_min = Vector((1e9, 1e9, 1e9))
    all_max = Vector((-1e9, -1e9, -1e9))

    for obj in mesh_objects:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        vol = bm.calc_volume(signed=True)

        # Count triangles accurately
        bm_tri = bm.copy()
        bmesh.ops.triangulate(bm_tri, faces=bm_tri.faces)
        tris = len(bm_tri.faces)
        bm_tri.free()
        bm.free()

        report["total_tris"] += tris
        report["parts"][obj.name] = {
            "tris": tris,
            "non_manifold_edges": non_manifold,
            "ngons": ngons,
            "signed_volume": round(vol, 6),
            "watertight_outward": (non_manifold == 0 and vol > 0.0),
        }
        if non_manifold > 0 or ngons > 0 or vol <= 0.0:
            report["passed"] = False

        for v in obj.data.vertices:
            wp = obj.matrix_world @ v.co
            all_min.x = min(all_min.x, wp.x)
            all_min.y = min(all_min.y, wp.y)
            all_min.z = min(all_min.z, wp.z)
            all_max.x = max(all_max.x, wp.x)
            all_max.y = max(all_max.y, wp.y)
            all_max.z = max(all_max.z, wp.z)

    dims = all_max - all_min
    report["bbox_min"] = [round(all_min.x, 4), round(all_min.y, 4), round(all_min.z, 4)]
    report["bbox_max"] = [round(all_max.x, 4), round(all_max.y, 4), round(all_max.z, 4)]
    report["dimensions"] = [round(dims.x, 4), round(dims.y, 4), round(dims.z, 4)]

    # 1. Polycount check: 2,500 - 4,500 triangles
    poly_ok = 2500 <= report["total_tris"] <= 4500
    report["checks"]["polycount_2500_4500"] = poly_ok

    # 2. Grounding check: bottom at Z = 0.000
    ground_ok = abs(all_min.z) < 1e-4
    report["checks"]["bottom_at_z0"] = ground_ok

    # 3. Straw <-> Umbrella Canopy clearance (anti-clipping)
    straw = bpy.data.objects["Drinking_Straw"]
    canopy = bpy.data.objects["Umbrella_Canopy"]
    stick = bpy.data.objects["Umbrella_Stick"]
    interior = bpy.data.objects["Coconut_Interior"]
    shell = bpy.data.objects["Coconut_Shell"]

    d_straw_canopy = min_mesh_distance(straw, canopy)
    d_straw_stick = min_mesh_distance(straw, stick)
    report["checks"]["straw_canopy_clearance_m"] = round(d_straw_canopy, 4)
    report["checks"]["straw_stick_clearance_m"] = round(d_straw_stick, 4)
    clearance_ok = d_straw_canopy >= 0.08 and d_straw_stick >= 0.04

    # 4. Anti-piercing: Straw and Stick must NOT penetrate below interior bowl or outside shell
    straw_min_z = min((straw.matrix_world @ v.co).z for v in straw.data.vertices)
    stick_min_z = min((stick.matrix_world @ v.co).z for v in stick.data.vertices)
    # Check vertices below mouth height stay strictly within interior cavity radius
    straw_inside_ok = True
    for v in straw.data.vertices:
        p = straw.matrix_world @ v.co
        if p.z < MOUTH_TOP_Z - 0.03:
            if p.z < INTERIOR_FLOOR_Z - 0.01 or math.hypot(p.x, p.y) > MOUTH_INNER_R - 0.002:
                straw_inside_ok = False
    stick_inside_ok = True
    for v in stick.data.vertices:
        p = stick.matrix_world @ v.co
        if p.z < MOUTH_TOP_Z - 0.03:
            if p.z < INTERIOR_FLOOR_Z - 0.01 or math.hypot(p.x, p.y) > MOUTH_INNER_R - 0.002:
                stick_inside_ok = False

    # 5. Interior clearance from OUTER green shell surface (>= 0.04m)
    # Build BVH strictly of the outer green shell faces (those facing radially outward / bottom)
    bm_outer = bmesh.new()
    bm_outer.from_mesh(shell.data)
    bmesh.ops.transform(bm_outer, matrix=shell.matrix_world, verts=bm_outer.verts)
    bm_outer.faces.ensure_lookup_table()
    center_shell = Vector((0.0, 0.0, SHELL_Z_CENTER))
    inner_faces = []
    for f in bm_outer.faces:
        fc = f.calc_center_median()
        radial = Vector((fc.x, fc.y, fc.z - center_shell.z))
        # Inner cavity faces point inward toward the shell center axis
        if fc.z > 0.30 and math.hypot(fc.x, fc.y) < 0.255 and f.normal.dot(radial) < 0.0:
            inner_faces.append(f)
    if inner_faces:
        bmesh.ops.delete(bm_outer, geom=inner_faces, context="FACES")
    bmesh.ops.triangulate(bm_outer, faces=bm_outer.faces)
    outer_shell_bvh = BVHTree.FromBMesh(bm_outer)
    bm_outer.free()

    min_int_to_outer = float("inf")
    for v in interior.data.vertices:
        p = interior.matrix_world @ v.co
        _, _, _, dist = outer_shell_bvh.find_nearest(p)
        if dist is not None and dist < min_int_to_outer:
            min_int_to_outer = dist
    int_min_z = min((interior.matrix_world @ v.co).z for v in interior.data.vertices)
    min_int_to_outer = min(min_int_to_outer, int_min_z)
    report["checks"]["interior_to_outer_shell_min_m"] = round(min_int_to_outer, 4)
    interior_clear_ok = min_int_to_outer >= 0.04

    report["checks"]["straw_min_z"] = round(straw_min_z, 4)
    report["checks"]["stick_min_z"] = round(stick_min_z, 4)
    report["checks"]["straw_no_pierce"] = straw_inside_ok
    report["checks"]["stick_no_pierce"] = stick_inside_ok
    report["checks"]["clearance_ok"] = clearance_ok
    report["checks"]["interior_clear_ok"] = interior_clear_ok

    if not (poly_ok and ground_ok and clearance_ok and straw_inside_ok and stick_inside_ok and interior_clear_ok):
        report["passed"] = False

    return report


# ============================================================================
# PREVIEW RENDERING (PURE WHITE #FFFFFF BG, EXACT sRGB FLAT LIGHTING)
# ============================================================================
def setup_preview_render(scene: bpy.types.Scene, width: int, height: int):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.transparent_max_bounces = 0

    # Standard view transform preserves exact sRGB HEX colors (AgX desaturates!)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False

    # World: Pure white (#FFFFFF) for Camera Rays, uniform bright ambient for diffuse rays
    # so flat matte surfaces preserve their exact HEX color without dark undersides.
    world = bpy.data.worlds.new("Preview_World")
    scene.world = world
    if not world.node_tree:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    mix = nt.nodes.new("ShaderNodeMixShader")
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_lit = nt.nodes.new("ShaderNodeBackground")

    bg_cam.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0

    # Uniform white illumination at 0.90 + gentle shadowless sun (~0.20) keeps average
    # surface brightness right at ~1.0x exact sRGB HEX while gently defining umbrella pleats.
    bg_lit.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_lit.inputs["Strength"].default_value = 0.92

    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_lit.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    # Gentle shadowless Sun light (no harsh shadows, subtle pleat & form readability)
    sun_data = bpy.data.lights.new(name="Preview_SoftSun", type="SUN")
    sun_data.energy = 0.22
    sun_data.color = (1.0, 1.0, 1.0)
    sun_data.use_shadow = False
    sun_obj = bpy.data.objects.new(name="Preview_SoftSun", object_data=sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(48.0), math.radians(15.0), math.radians(-30.0))

    return world, sun_obj


def create_aimed_camera(name: str, location: Vector, target: Vector, up_vec: Vector = None, ortho: bool = False, lens: float = 55.0, ortho_scale: float = 1.65):
    cam_data = bpy.data.cameras.new(name)
    if ortho:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
    else:
        cam_data.type = "PERSP"
        cam_data.lens = lens
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0

    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    cam_obj.location = location

    forward = (target - location).normalized()
    if up_vec is None:
        up_vec = Vector((0.0, 0.0, 1.0))
    # Build right-handed camera basis: -Z = forward, +Y = up, +X = right
    right = forward.cross(up_vec).normalized()
    true_up = right.cross(forward).normalized()
    rot_mat = Matrix((
        (right.x, true_up.x, -forward.x, 0.0),
        (right.y, true_up.y, -forward.y, 0.0),
        (right.z, true_up.z, -forward.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    cam_obj.matrix_world = Matrix.Translation(location) @ rot_mat
    return cam_obj


def render_previews(scene: bpy.types.Scene):
    # Target center of the coconut drink bounding box
    target = Vector((-0.01, -0.02, 0.66))

    # 1. Render preview_3_4.png (1024x1024 crisp 3/4 hero shot)
    setup_preview_render(scene, 1024, 1024)
    cam_34 = create_aimed_camera(
        "Cam_3_4",
        location=target + Vector((1.75, -2.55, 1.10)),
        target=target,
        ortho=False,
        lens=60.0,
    )
    scene.camera = cam_34
    scene.render.filepath = PREVIEW_34_PATH
    bpy.ops.render.render(write_still=True)

    # 2. Render 6-view turnaround (2x3 grid matching anh2.jpg, 640x640 per tile -> 1920x1280)
    tile_w, tile_h = 640, 640
    scene.render.resolution_x = tile_w
    scene.render.resolution_y = tile_h

    dist = 3.2
    # 6 views matching anh2.jpg & spec Section 6:
    # Row 1: Front (0°), Side Profile Right (90°), 3/4 (45°)
    # Row 2: Back (180°), Bottom (Underneath), Top-down
    views = [
        # (name, location, target, up_vec, ortho, ortho_scale)
        ("Front", target + Vector((0.0, -dist, 0.08)), target, Vector((0, 0, 1)), True, 1.62),
        ("Side_Right", target + Vector((dist, 0.0, 0.08)), target, Vector((0, 0, 1)), True, 1.62),
        ("Three_Quarter", target + Vector((1.55, -2.35, 1.05)), target, Vector((0, 0, 1)), True, 1.66),
        ("Back", target + Vector((0.0, dist, 0.08)), target, Vector((0, 0, 1)), True, 1.62),
        ("Bottom", Vector((0.0, 0.0, -dist + 0.45)), Vector((0.0, 0.0, 0.45)), Vector((0, -1, 0)), True, 1.48),
        ("Top", Vector((0.0, 0.0, dist + 0.65)), Vector((0.0, 0.0, 0.65)), Vector((0, 1, 0)), True, 1.56),
    ]

    tiles = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for v_name, loc, tgt, up, is_ortho, o_scale in views:
            cam = create_aimed_camera(
                f"Cam_{v_name}",
                location=loc,
                target=tgt,
                up_vec=up,
                ortho=is_ortho,
                ortho_scale=o_scale,
            )
            scene.camera = cam
            tile_path = os.path.join(tmpdir, f"{v_name}.png")
            scene.render.filepath = tile_path
            bpy.ops.render.render(write_still=True)

            img = bpy.data.images.load(tile_path)
            arr = np.empty(tile_w * tile_h * 4, dtype=np.float32)
            img.pixels.foreach_get(arr)
            arr = arr.reshape((tile_h, tile_w, 4))
            tiles.append(arr)
            bpy.data.images.remove(img)

    # Composite 2 rows x 3 columns (note: Blender image arrays have row 0 at bottom)
    # Top row in final image = tiles[0], tiles[1], tiles[2] -> goes into upper half [tile_h : 2*tile_h]
    # Bottom row in final image = tiles[3], tiles[4], tiles[5] -> goes into lower half [0 : tile_h]
    grid_w = tile_w * 3
    grid_h = tile_h * 2
    canvas = np.ones((grid_h, grid_w, 4), dtype=np.float32)

    for col in range(3):
        # Row 1 (top)
        canvas[tile_h:2 * tile_h, col * tile_w:(col + 1) * tile_w, :] = tiles[col]
        # Row 2 (bottom)
        canvas[0:tile_h, col * tile_w:(col + 1) * tile_w, :] = tiles[3 + col]

    out_img = bpy.data.images.new("Turnaround_Grid", width=grid_w, height=grid_h, alpha=False)
    out_img.pixels.foreach_set(canvas.ravel())
    out_img.filepath_raw = TURNAROUND_PATH
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)


# ============================================================================
# GLB INSPECTION HELPER
# ============================================================================
def inspect_glb(glb_path: str) -> dict:
    with open(glb_path, "rb") as f:
        magic, version, length = struct.unpack("<III", f.read(12))
        chunk_len, chunk_type = struct.unpack("<II", f.read(8))
        json_bytes = f.read(chunk_len)
    data = json.loads(json_bytes.decode("utf-8"))
    return {
        "file_size_bytes": os.path.getsize(glb_path),
        "gltf_version": version,
        "nodes": [n.get("name") for n in data.get("nodes", [])],
        "meshes": [m.get("name") for m in data.get("meshes", [])],
        "materials": [m.get("name") for m in data.get("materials", [])],
    }


# ============================================================================
# MAIN PIPELINE
# ============================================================================
def main():
    # Start from a completely clean factory scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    # Dedicated asset collection for clean linking/instancing in Phase 2
    asset_col = bpy.data.collections.new("CoconutDrink_Asset")
    scene.collection.children.link(asset_col)

    # Create 6 exact sRGB flat stylized materials
    mats = {
        part: create_stylized_material(MATERIAL_NAMES[part], hex_val)
        for part, hex_val in COLORS_HEX.items()
    }

    # Create Root Empty at (0, 0, 0) Bottom-Center Pivot
    root = bpy.data.objects.new("Root_CoconutDrink", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.25
    asset_col.objects.link(root)

    # Build all 6 separate parts
    shell_obj = build_coconut_shell(asset_col, mats["Coconut_Shell"], root)
    rim_obj = build_coconut_cut_rim(asset_col, mats["Coconut_CutRim"], root)
    interior_obj = build_coconut_interior(asset_col, mats["Coconut_Interior"], root)
    straw_obj = build_drinking_straw(asset_col, mats["Drinking_Straw"], root)
    stick_obj = build_umbrella_stick(asset_col, mats["Umbrella_Stick"], root)
    canopy_obj = build_umbrella_canopy(asset_col, mats["Umbrella_Canopy"], root)

    mesh_objects = [shell_obj, rim_obj, interior_obj, straw_obj, stick_obj, canopy_obj]

    # Exact grounding to Z=0.000m + Apply/identity transforms + clean UVs
    ground_and_apply_transforms(root, mesh_objects)
    unwrap_clean_uvs(mesh_objects)

    # Run automated geometry & anti-clipping validation
    report = validate_model(root, mesh_objects)
    print("\n" + "=" * 72)
    print("PHASE 1 VALIDATION REPORT (coconut_drink)")
    print("=" * 72)
    print(json.dumps(report, indent=2))
    print("=" * 72)

    if not report["passed"]:
        raise RuntimeError("Coconut Drink validation failed! See report above.")

    # Save clean .blend (NO cameras, NO lights, NO helpers!)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"[SAVED] {BLEND_PATH}")

    # Export clean glTF 2.0 (.glb, +Y Up)
    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_normals=True,
        export_materials="EXPORT",
        use_selection=False,
    )
    glb_info = inspect_glb(GLB_PATH)
    print(f"[EXPORTED] {GLB_PATH} -> {json.dumps(glb_info)}")

    # Render turnaround & 3/4 previews (in-memory lights & cameras, never saved into .blend)
    render_previews(scene)
    print(f"[RENDERED] {PREVIEW_34_PATH}")
    print(f"[RENDERED] {TURNAROUND_PATH}")


if __name__ == "__main__":
    main()
