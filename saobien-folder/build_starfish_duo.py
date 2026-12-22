"""
Starfish Duo (Cap Sao Bien) - Automated Blender 5.3 Python (bpy) Pipeline
=========================================================================
Generates:
  1. starfish_duo.blend      - Clean source file with Root_Starfish_Duo hierarchy
  2. starfish_duo.glb        - glTF 2.0 (+Y Up), ready for Antigravity / WebGL
  3. preview_turnaround.png  - 2x3 six-angle turnaround on pure #FFFFFF
  4. preview_3_4.png         - 1200x1200 hero 3/4 preview on pure #FFFFFF

Usage (headless):
  blender --background --python build_starfish_duo.py
"""

import math
import os
import sys
import tempfile

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


# ==============================================================================
# CONFIGURATION & COLOR PALETTE (sRGB HEX)
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

OUT_BLEND = os.path.join(SCRIPT_DIR, "starfish_duo.blend")
OUT_GLB = os.path.join(SCRIPT_DIR, "starfish_duo.glb")
OUT_TURNAROUND = os.path.join(SCRIPT_DIR, "preview_turnaround.png")
OUT_HERO_34 = os.path.join(SCRIPT_DIR, "preview_3_4.png")

PALETTE = {
    "M_Starfish_Primary_Upper": "#FFAF1A",
    "M_Starfish_Primary_Rim": "#FFEBD0",
    "M_Starfish_Secondary_Upper": "#6859E3",
    "M_Starfish_Secondary_Rim": "#DCD4FF",
}

TARGET_BBOX_X = 1.20       # meters (width)
TARGET_BBOX_Y = 1.05       # meters (depth in Blender / Z in glTF)
SECONDARY_SCALE = 0.62     # ~62% of primary
TARGET_GAP_MIN = 0.008     # meters
TARGET_GAP_MAX = 0.012     # meters
TARGET_GAP_IDEAL = 0.010   # meters


# ==============================================================================
# COLOR & MATERIAL HELPERS
# ==============================================================================
def srgb_channel_to_linear(c: float) -> float:
    """Exact IEC 61966-2-1 sRGB to Linear RGB conversion."""
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_code: str) -> tuple[float, float, float, float]:
    h = hex_code.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return (
        srgb_channel_to_linear(r),
        srgb_channel_to_linear(g),
        srgb_channel_to_linear(b),
        1.0,
    )


def create_stylized_material(name: str, hex_code: str) -> bpy.types.Material:
    """Create stylized matte PBR material with exact sRGB-calibrated color."""
    mat = bpy.data.materials.new(name=name)
    # In Blender 5.x, node_tree is active by default; avoid deprecated use_nodes check
    if mat.node_tree is None:
        mat.use_nodes = True

    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        nt.nodes.clear()
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    rgba = hex_to_linear_rgba(hex_code)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.92
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.05
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = 0.05

    return mat


# ==============================================================================
# PURE-QUAD 5-ARM CHUBBY STARFISH GENERATOR (80-SEGMENT SILHOUETTE)
# ==============================================================================
def clustered_theta(idx: int, total: int, strength: float = 0.032) -> float:
    """
    Smooth monotonic angular parameterization that gently clusters vertices
    around the 5 high-curvature arm tips (cos 5*theta = +1) for silky-smooth
    silhouettes with zero polygonal faceting.
    """
    t = 2.0 * math.pi * idx / total
    return t - strength * math.sin(5.0 * t)


def star_radius(theta: float, r_base: float, a1: float = 0.275, a2: float = 0.036) -> float:
    """
    Smooth 5-pointed chubby stylized star radial contour matching anh1.jpg & anh2.jpg.
    Gentle positive a2 gives plump tapered arms with softly rounded tips and
    cozy U-shaped valleys (valley-to-tip ratio ~= 0.58).
    """
    return r_base * (1.0 + a1 * math.cos(5.0 * theta) + a2 * math.cos(10.0 * theta))


def dome_height(u_dom: float, z_seam: float, h_total: float) -> float:
    """
    Smooth puffy convex cushion dome profile for the upper body (~60% thickness).
    u_dom in [0.0, 1.0]: 0 = center peak, 1 = perimeter seam.
    """
    u = max(0.0, min(1.0, u_dom))
    t = max(0.0, 1.0 - (u ** 2.2))
    return z_seam + (h_total - z_seam) * (t ** 0.54)


def _add_2to4_ring(
    bm: bmesh.types.BMesh,
    ring_in: list[bmesh.types.BMVert],
    ring_out: list[bmesh.types.BMVert],
    mat_idx: int,
    flip: bool = False,
) -> None:
    """
    Pure-quad 2-to-4 doubling transition (N -> 2N edges, 3 quads per 2 inner edges).
    Zero triangles, zero T-junctions, max valence 5.
    """
    n_in = len(ring_in)
    n_out = len(ring_out)
    assert n_out == 2 * n_in

    def make_quad(v0, v1, v2, v3):
        verts = (v0, v3, v2, v1) if flip else (v0, v1, v2, v3)
        f = bm.faces.new(verts)
        f.material_index = mat_idx
        f.smooth = True

    for pair in range(n_in // 2):
        i0 = 2 * pair
        a = ring_in[i0]
        b = ring_in[(i0 + 1) % n_in]
        c = ring_in[(i0 + 2) % n_in]
        o0 = 4 * pair
        p0 = ring_out[o0]
        p1 = ring_out[o0 + 1]
        p2 = ring_out[o0 + 2]
        p3 = ring_out[o0 + 3]
        p4 = ring_out[(o0 + 4) % n_out]
        make_quad(a, b, p1, p0)
        make_quad(b, p3, p2, p1)
        make_quad(b, c, p4, p3)


def _add_cap_quads_80(
    bm: bmesh.types.BMesh,
    center_v: bmesh.types.BMVert,
    r10: list[bmesh.types.BMVert],
    r20: list[bmesh.types.BMVert],
    r40: list[bmesh.types.BMVert],
    r80: list[bmesh.types.BMVert],
    mat_idx: int,
    flip: bool = False,
) -> None:
    """
    Build a 100% pure-quad cap from valence-5 center -> 10 -> 20 -> 40 -> 80 verts.
    - Core: 5 quads (10 edges)
    - 10 -> 20: 15 quads
    - 20 -> 40: 30 quads
    - 40 -> 80: 60 quads
    Total: 110 pure quads, zero triangles, zero N-gons, max valence 5.
    """
    def make_quad(v0, v1, v2, v3):
        verts = (v0, v3, v2, v1) if flip else (v0, v1, v2, v3)
        f = bm.faces.new(verts)
        f.material_index = mat_idx
        f.smooth = True

    # 1. Center 5-quad pentagonal core (10 outer edges)
    for i in range(5):
        a = r10[2 * i]
        b = r10[2 * i + 1]
        c = r10[(2 * i + 2) % 10]
        make_quad(center_v, a, b, c)

    # 2. Three clean 2-to-4 doubling rings: 10 -> 20 -> 40 -> 80
    _add_2to4_ring(bm, r10, r20, mat_idx=mat_idx, flip=flip)
    _add_2to4_ring(bm, r20, r40, mat_idx=mat_idx, flip=flip)
    _add_2to4_ring(bm, r40, r80, mat_idx=mat_idx, flip=flip)


def _bridge_rings(
    bm: bmesh.types.BMesh,
    ring_a: list[bmesh.types.BMVert],
    ring_b: list[bmesh.types.BMVert],
    mat_idx: int,
) -> None:
    """Connect two 80-vertex rings with 80 outward-facing CCW quads."""
    n = len(ring_a)
    for i in range(n):
        j = (i + 1) % n
        f = bm.faces.new((ring_a[i], ring_a[j], ring_b[j], ring_b[i]))
        f.material_index = mat_idx
        f.smooth = True


def create_starfish_object(
    name: str,
    r_tip: float,
    height: float,
    mat_upper: bpy.types.Material,
    mat_rim: bpy.types.Material,
) -> bpy.types.Object:
    """
    Build a single watertight, pure-quad, chubby 5-arm starfish mesh (80-segment silhouette).
    - Bottom flat contact patch sits at exact Z = 0.0.
    - Base Rim (~40% height, material slot 1) forms a plush rounded outer cushion
      that softly frames the Upper Body dome (~60% height, material slot 0).
    - 1,020 quads (= 2,040 tris) per starfish -> 4,080 tris total (within 2,500-4,500),
      0 N-gons, 0 non-manifold edges, ultra-smooth rounded tips.
    """
    bm = bmesh.new()

    a1 = 0.275
    a2 = 0.036
    r_base = r_tip / (1.0 + a1 + a2)

    # Balanced pastel framing rim matching anh1.jpg & anh2.jpg
    rim_const_inset = 0.068 * r_tip

    def outer_r(theta: float) -> float:
        return star_radius(theta, r_base, a1, a2)

    def seam_r(theta: float) -> float:
        r_out = outer_r(theta)
        r_prop = 0.895 * r_out
        r_const = r_out - rim_const_inset
        return 0.50 * r_prop + 0.50 * r_const

    z_seam = 0.40 * height

    def pt_top_dome(theta: float, u_dom: float) -> Vector:
        r = u_dom * seam_r(theta)
        z = dome_height(u_dom, z_seam, height)
        return Vector((r * math.cos(theta), r * math.sin(theta), z))

    def pt_profile(theta: float, frac_outer: float, z_val: float, from_seam: bool = False) -> Vector:
        if from_seam:
            r = seam_r(theta) + frac_outer * (outer_r(theta) - seam_r(theta))
        else:
            r = frac_outer * outer_r(theta)
        return Vector((r * math.cos(theta), r * math.sin(theta), z_val))

    # --- TOP CAP (valence-5 center -> 10 -> 20 -> 40 -> 80 verts, Upper Body mat=0) ---
    top_center = bm.verts.new(Vector((0.0, 0.0, height)))
    top_r10 = [bm.verts.new(pt_top_dome(clustered_theta(k, 10), 0.14)) for k in range(10)]
    top_r20 = [bm.verts.new(pt_top_dome(clustered_theta(k, 20), 0.28)) for k in range(20)]
    top_r40 = [bm.verts.new(pt_top_dome(clustered_theta(k, 40), 0.45)) for k in range(40)]
    top_r80 = [bm.verts.new(pt_top_dome(clustered_theta(k, 80), 0.62)) for k in range(80)]

    _add_cap_quads_80(bm, top_center, top_r10, top_r20, top_r40, top_r80, mat_idx=0, flip=False)

    # --- UPPER DOME CONCENTRIC RINGS (80 verts each, Upper Body mat=0) ---
    dome_rings_spec = [
        0.78,   # outer dome slope
        0.91,   # rounded upper shoulder bevel 1
        0.975,  # rounded upper shoulder bevel 2
        1.000,  # seam loop (z = 0.40 * height)
    ]
    prev_ring = top_r80
    for u_dom in dome_rings_spec:
        curr_ring = [bm.verts.new(pt_top_dome(clustered_theta(k, 80), u_dom)) for k in range(80)]
        _bridge_rings(bm, prev_ring, curr_ring, mat_idx=0)
        prev_ring = curr_ring

    # --- BASE RIM OUTER CUSHION & BOTTOM BEVEL (80 verts each, Base Rim mat=1) ---
    rim_profile_spec = [
        # (from_seam, frac, z_frac)
        (True,  0.52, 0.404),  # plush top shelf of pastel base rim (visible from top & 3/4)
        (True,  0.90, 0.365),  # outer upper rim bevel
        (True,  1.00, 0.270),  # full rim belly
        (False, 0.992, 0.145), # lower rim curve
        (False, 0.945, 0.042), # bottom bevel 1
        (False, 0.855, 0.000), # flat floor contact perimeter (exact Z = 0)
    ]
    for from_seam, frac, z_frac in rim_profile_spec:
        curr_ring = [
            bm.verts.new(pt_profile(clustered_theta(k, 80), frac, z_frac * height, from_seam=from_seam))
            for k in range(80)
        ]
        _bridge_rings(bm, prev_ring, curr_ring, mat_idx=1)
        prev_ring = curr_ring

    # --- BOTTOM FLAT CAP (80 -> 40 -> 20 -> 10 -> center, exact Z = 0.0, Base Rim mat=1) ---
    bot_r80 = [bm.verts.new(pt_profile(clustered_theta(k, 80), 0.62, 0.0)) for k in range(80)]
    _bridge_rings(bm, prev_ring, bot_r80, mat_idx=1)

    bot_r40 = [bm.verts.new(pt_profile(clustered_theta(k, 40), 0.44, 0.0)) for k in range(40)]
    bot_r20 = [bm.verts.new(pt_profile(clustered_theta(k, 20), 0.27, 0.0)) for k in range(20)]
    bot_r10 = [bm.verts.new(pt_profile(clustered_theta(k, 10), 0.14, 0.0)) for k in range(10)]
    bot_center = bm.verts.new(Vector((0.0, 0.0, 0.0)))

    _add_cap_quads_80(bm, bot_center, bot_r10, bot_r20, bot_r40, bot_r80, mat_idx=1, flip=True)

    # --- CLEAN NON-OVERLAPPING PLANAR UVs (Upper Island left, Rim Island right) ---
    uv_layer = bm.loops.layers.uv.new("UVMap")
    uv_scale = 0.42 / max(r_tip, 1e-6)
    for face in bm.faces:
        cx_uv = 0.25 if face.material_index == 0 else 0.75
        for loop in face.loops:
            co = loop.vert.co
            u = cx_uv + co.x * uv_scale
            v = 0.50 + co.y * uv_scale
            # Slight radial push for lower rim side walls to avoid UV fold
            if face.material_index == 1 and co.z > 0.001:
                radial = Vector((co.x, co.y))
                rl = radial.length
                if rl > 1e-6:
                    push = (co.z / height) * 0.08
                    u += (radial.x / rl) * push
                    v += (radial.y / rl) * push
            loop[uv_layer].uv = (u, v)

    # Finalize BMesh: Merge by Distance & Recalculate Normals Outward
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat_upper)
    obj.data.materials.append(mat_rim)
    return obj


# ==============================================================================
# ANTI-CLIPPING BVHTREE SOLVER & ALIGNMENT
# ==============================================================================
def compute_bvh_clearance(obj_a: bpy.types.Object, obj_b: bpy.types.Object) -> tuple[int, float]:
    """
    Compute exact number of overlapping triangles and minimum 3D Euclidean
    surface-to-surface distance between two world-space meshes.
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_a = obj_a.evaluated_get(depsgraph)
    eval_b = obj_b.evaluated_get(depsgraph)

    bm_a = bmesh.new()
    bm_a.from_mesh(eval_a.to_mesh())
    bmesh.ops.transform(bm_a, matrix=obj_a.matrix_world, verts=bm_a.verts)

    bm_b = bmesh.new()
    bm_b.from_mesh(eval_b.to_mesh())
    bmesh.ops.transform(bm_b, matrix=obj_b.matrix_world, verts=bm_b.verts)

    bvh_a = BVHTree.FromBMesh(bm_a)
    bvh_b = BVHTree.FromBMesh(bm_b)

    overlaps = len(bvh_a.overlap(bvh_b))

    min_dist = float("inf")
    for v in bm_b.verts:
        _, _, _, dist = bvh_a.find_nearest(v.co)
        if dist is not None and dist < min_dist:
            min_dist = dist
    for v in bm_a.verts:
        _, _, _, dist = bvh_b.find_nearest(v.co)
        if dist is not None and dist < min_dist:
            min_dist = dist

    bm_a.free()
    bm_b.free()
    eval_a.to_mesh_clear()
    eval_b.to_mesh_clear()
    return overlaps, min_dist


def world_bbox(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    xs, ys, zs = [], [], []
    for obj in objs:
        for corner in obj.bound_box:
            w = obj.matrix_world @ Vector(corner)
            xs.append(w.x)
            ys.append(w.y)
            zs.append(w.z)
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def solve_layout_and_clearance(
    primary: bpy.types.Object,
    secondary: bpy.types.Object,
) -> tuple[int, float, Vector]:
    """
    Position Secondary in Primary's upper-right bay (+X, +Y in Blender) matching
    anh1.jpg & anh2.jpg, guarantee exact BVHTree surface gap in [0.008m, 0.012m],
    scale XY cleanly to hit target bounding box (~1.20m x 1.05m), and place
    combined Bottom-Center at exact (0, 0, 0).
    """
    # Orientation matching anh1.jpg & anh2.jpg:
    # Yellow tips at -78, -6, +66, +138, -150 deg (valley at +30 deg facing Purple)
    primary.rotation_euler = (0.0, 0.0, math.radians(-6.0))
    secondary.rotation_euler = (0.0, 0.0, math.radians(-2.0))
    primary.location = Vector((0.0, 0.0, 0.0))

    # Direction vector from Primary toward Secondary:
    # ~35 deg nestles Purple cleanly into Yellow's upper-right bay (+X, +Y in Blender)
    # yielding total BBox ~ 1.20m (X) x 1.05m (Y)
    dir_angle = math.radians(35.0)
    dir_vec = Vector((math.cos(dir_angle), math.sin(dir_angle), 0.0))

    # Binary search center-to-center distance so surface gap == TARGET_GAP_IDEAL
    lo, hi = 0.35, 0.90
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        secondary.location = dir_vec * mid
        bpy.context.view_layer.update()
        overlaps, dist = compute_bvh_clearance(primary, secondary)
        if overlaps > 0 or dist < TARGET_GAP_IDEAL:
            lo = mid
        else:
            hi = mid

    secondary.location = dir_vec * hi
    bpy.context.view_layer.update()

    # Check combined X width and adjust uniform XY scale gently to land near 1.20m x 1.05m
    bmin, bmax = world_bbox([primary, secondary])
    cur_w = bmax.x - bmin.x
    scale_xy = TARGET_BBOX_X / cur_w

    # Scale both meshes in XY (preserving Z height within 0.18-0.24m)
    for obj in (primary, secondary):
        obj.scale = (scale_xy, scale_xy, 1.0)
    secondary.location = Vector((secondary.location.x * scale_xy, secondary.location.y * scale_xy, 0.0))
    bpy.context.view_layer.update()

    # Re-solve exact gap after XY scaling so clearance stays strictly ~0.010m
    lo, hi = secondary.location.length * 0.85, secondary.location.length * 1.15
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        secondary.location = dir_vec * mid
        bpy.context.view_layer.update()
        overlaps, dist = compute_bvh_clearance(primary, secondary)
        if overlaps > 0 or dist < TARGET_GAP_IDEAL:
            lo = mid
        else:
            hi = mid
    secondary.location = dir_vec * hi
    bpy.context.view_layer.update()

    # Center combined bounding box Bottom-Center at exact (0, 0, 0)
    bmin, bmax = world_bbox([primary, secondary])
    cx = 0.5 * (bmin.x + bmax.x)
    cy = 0.5 * (bmin.y + bmax.y)
    shift = Vector((-cx, -cy, -bmin.z))

    primary.location += shift
    secondary.location += shift
    bpy.context.view_layer.update()

    # Bake transforms into mesh vertices so Location=(0,0,0), Rotation=(0,0,0), Scale=(1,1,1)
    for obj in (primary, secondary):
        mat_w = obj.matrix_world.copy()
        obj.data.transform(mat_w)
        obj.matrix_world = Matrix.Identity(4)
        obj.data.update()

    # Clamp any sub-micron floor vertices to exact Z = 0.0000
    for obj in (primary, secondary):
        min_z = min(v.co.z for v in obj.data.vertices)
        if abs(min_z) > 1e-9:
            for v in obj.data.vertices:
                v.co.z -= min_z
        for v in obj.data.vertices:
            if abs(v.co.z) < 1e-6:
                v.co.z = 0.0
        obj.data.update()

    bpy.context.view_layer.update()
    overlaps, final_gap = compute_bvh_clearance(primary, secondary)
    bmin, bmax = world_bbox([primary, secondary])
    return overlaps, final_gap, (bmax - bmin)


# ==============================================================================
# AUTOMATED QA GATE
# ==============================================================================
def run_qa_checks(
    root: bpy.types.Object,
    primary: bpy.types.Object,
    secondary: bpy.types.Object,
    overlaps: int,
    min_gap: float,
) -> dict:
    """Validate topology, manifoldness, normals, transforms, bbox, and anti-clipping."""
    report = {"meshes": {}, "total_tris": 0, "total_quads": 0, "passed": True}

    for obj in (primary, secondary):
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

        # Write cleaned data back
        bm.to_mesh(obj.data)
        obj.data.update()

        non_manifold_edges = sum(1 for e in bm.edges if not e.is_manifold)
        loose_verts = sum(1 for v in bm.verts if len(v.link_edges) == 0)
        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        quads = sum(1 for f in bm.faces if len(f.verts) == 4)
        tris = sum(len(f.verts) - 2 for f in bm.faces)
        vol = bm.calc_volume(signed=True)
        min_z = min(v.co.z for v in bm.verts)
        max_z = max(v.co.z for v in bm.verts)
        bm.free()

        loc_ok = obj.location.length < 1e-6
        rot_ok = Vector(obj.rotation_euler).length < 1e-6
        scl_ok = (Vector(obj.scale) - Vector((1.0, 1.0, 1.0))).length < 1e-6

        report["meshes"][obj.name] = {
            "quads": quads,
            "tris": tris,
            "ngons": ngons,
            "non_manifold_edges": non_manifold_edges,
            "loose_verts": loose_verts,
            "signed_volume": vol,
            "min_z": min_z,
            "max_z": max_z,
            "transforms_identity": loc_ok and rot_ok and scl_ok,
        }
        report["total_quads"] += quads
        report["total_tris"] += tris

        if non_manifold_edges != 0 or loose_verts != 0 or ngons != 0 or vol <= 0.0 or not (loc_ok and rot_ok and scl_ok):
            report["passed"] = False

    bmin, bmax = world_bbox([primary, secondary])
    dims = bmax - bmin
    report["bbox_min"] = tuple(round(x, 5) for x in bmin)
    report["bbox_max"] = tuple(round(x, 5) for x in bmax)
    report["dims"] = tuple(round(x, 5) for x in dims)
    report["overlaps"] = overlaps
    report["min_gap_m"] = round(min_gap, 5)
    report["root_identity"] = (
        root.location.length < 1e-6
        and Vector(root.rotation_euler).length < 1e-6
        and (Vector(root.scale) - Vector((1.0, 1.0, 1.0))).length < 1e-6
    )

    if not (2500 <= report["total_tris"] <= 4500):
        report["passed"] = False
    if overlaps != 0 or not (TARGET_GAP_MIN <= min_gap <= TARGET_GAP_MAX):
        report["passed"] = False
    if abs(bmin.z) > 1e-5 or not report["root_identity"]:
        report["passed"] = False

    print("\n" + "=" * 68)
    print("STARFISH DUO - AUTOMATED QA REPORT")
    print("=" * 68)
    for mname, info in report["meshes"].items():
        print(
            f"  {mname}: quads={info['quads']} | tris={info['tris']} | "
            f"ngons={info['ngons']} | non_manifold={info['non_manifold_edges']} | "
            f"loose={info['loose_verts']} | vol={info['signed_volume']:.5f}m3 | "
            f"Z=[{info['min_z']:.4f}, {info['max_z']:.4f}] | identity={info['transforms_identity']}"
        )
    print(f"  TOTAL POLYCOUNT : {report['total_quads']} quads / {report['total_tris']} tris (Target: 2500-4500)")
    print(f"  BOUNDING BOX    : X={dims.x:.4f}m, Y={dims.y:.4f}m, Z={dims.z:.4f}m")
    print(f"  BBOX MIN / MAX  : min={report['bbox_min']} | max={report['bbox_max']}")
    print(f"  ANTI-CLIPPING   : overlaps={overlaps} | min_gap={min_gap:.5f}m (Target: 0.008-0.012m)")
    print(f"  ROOT IDENTITY   : {report['root_identity']}")
    print(f"  QA STATUS       : {'PASSED' if report['passed'] else 'FAILED'}")
    print("=" * 68 + "\n")

    if not report["passed"]:
        raise RuntimeError("QA checks failed! Inspect report above.")
    return report


# ==============================================================================
# RENDERING & NATIVE NUMPY TURNAROUND COMPOSITOR
# ==============================================================================
# Minimal crisp 5x7 uppercase bitmap font (pure numpy, zero external deps)
FONT_5X7 = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
}


def draw_label_centered(canvas: np.ndarray, text: str, cx: int, y_bottom: int, scale: int = 3, color=(0.18, 0.17, 0.28)) -> None:
    """
    Draw crisp text centered at (cx, y_bottom) in Blender bottom-up image coordinates.
    canvas shape: (H, W, 4), float32 in [0, 1].
    """
    text = text.upper()
    char_w = 5 * scale
    gap = 2 * scale
    total_w = len(text) * char_w + max(0, len(text) - 1) * gap
    x0 = cx - total_w // 2
    for idx, ch in enumerate(text):
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        gx = x0 + idx * (char_w + gap)
        for row_idx, row_str in enumerate(glyph):
            # row 0 is top of glyph -> higher y in bottom-up image
            py0 = y_bottom + (6 - row_idx) * scale
            for col_idx, bit in enumerate(row_str):
                if bit == "1":
                    px0 = gx + col_idx * scale
                    canvas[py0 : py0 + scale, px0 : px0 + scale, 0] = color[0]
                    canvas[py0 : py0 + scale, px0 : px0 + scale, 1] = color[1]
                    canvas[py0 : py0 + scale, px0 : px0 + scale, 2] = color[2]
                    canvas[py0 : py0 + scale, px0 : px0 + scale, 3] = 1.0


def setup_flat_studio_scene() -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    """
    Configure Blender 5.3 EEVEE for pure #FFFFFF background, exact sRGB Standard
    color transform, uniform ambient illumination, and zero harsh shadows.
    """
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False

    # Critical for exact HEX fidelity and pure #FFFFFF white background
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # Reduce specular/bloom/shadow harshness if EEVEE attributes exist
    eevee = scene.eevee
    if hasattr(eevee, "taa_render_samples"):
        eevee.taa_render_samples = 64
    if hasattr(eevee, "use_shadows"):
        eevee.use_shadows = False

    # World shader: Light Path (Is Camera Ray) separates pure #FFFFFF background
    # from clean uniform soft ambient illumination on the model
    world = bpy.data.worlds.new("Studio_White_World")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_light = nt.nodes.new("ShaderNodeBackground")
    bg_light.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_light.inputs["Strength"].default_value = 0.90

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0

    mix = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputWorld")

    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_light.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    # Gentle shadowless fill lights so 3D cushion curvature & bevels read subtly
    # while keeping HEX colors bright, flat, and clean on top & bottom
    lights = []
    light_specs = [
        ("Key_Soft_Fill", (0.28, -0.35, 1.0), 0.16),
        ("Bottom_Soft_Fill", (-0.15, 0.20, -1.0), 0.08),
    ]
    for lname, direction, energy in light_specs:
        ldata = bpy.data.lights.new(name=lname, type="SUN")
        ldata.energy = energy
        ldata.color = (1.0, 1.0, 1.0)
        if hasattr(ldata, "use_shadow"):
            ldata.use_shadow = False
        lobj = bpy.data.objects.new(name=lname, object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        rot_quat = Vector(direction).normalized().to_track_quat("Z", "Y")
        lobj.rotation_euler = rot_quat.to_euler()
        lights.append(lobj)

    cam_data = bpy.data.cameras.new("Preview_Camera")
    cam_obj = bpy.data.objects.new("Preview_Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    return cam_obj, lights


def point_camera_at(cam_obj: bpy.types.Object, pos: Vector, target: Vector, up_axis: str = "Y") -> None:
    cam_obj.location = pos
    direction = (target - pos).normalized()
    # Handle straight-down top view cleanly (+Y up on screen)
    if abs(direction.z) > 0.999:
        cam_obj.rotation_euler = (0.0, 0.0, 0.0) if direction.z < 0 else (math.pi, 0.0, 0.0)
    else:
        rot_quat = direction.to_track_quat("-Z", up_axis)
        cam_obj.rotation_euler = rot_quat.to_euler()


def render_previews(primary: bpy.types.Object, secondary: bpy.types.Object) -> None:
    """Render 1200x1200 hero 3/4 preview and 1800x1200 2x3 turnaround sheet."""
    scene = bpy.context.scene
    cam_obj, lights = setup_flat_studio_scene()

    bmin, bmax = world_bbox([primary, secondary])
    center = 0.5 * (bmin + bmax)
    dims = bmax - bmin
    max_span = max(dims.x, dims.y, dims.z)

    # ------------------------------------------------------------------
    # 1. Hero 3/4 Preview (preview_3_4.png, 1200 x 1200, matching anh2.jpg)
    # ------------------------------------------------------------------
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 1200
    scene.render.resolution_percentage = 100
    cam_obj.data.type = "PERSP"
    cam_obj.data.lens = 55.0

    # Front-left-above 3/4 hero view matching anh2.jpg, cleanly centered in frame
    az_34 = math.radians(-20.0)
    el_34 = math.radians(42.0)
    dist_34 = 2.02
    target_34 = center + Vector((0.0, 0.02, -0.02))
    pos_34 = target_34 + Vector((
        dist_34 * math.cos(el_34) * math.sin(az_34),
        -dist_34 * math.cos(el_34) * math.cos(az_34),
        dist_34 * math.sin(el_34),
    ))
    point_camera_at(cam_obj, pos_34, target_34)
    scene.render.filepath = OUT_HERO_34
    bpy.ops.render.render(write_still=True)

    # ------------------------------------------------------------------
    # 2. 6-Angle 2x3 Turnaround Grid (preview_turnaround.png, 1800 x 1200)
    #    Row 1: Front | Side (0 deg pure profile) | Back
    #    Row 2: Left  | Top (90 deg top-down)     | Right
    # ------------------------------------------------------------------
    tile_w, tile_h = 600, 600
    scene.render.resolution_x = tile_w
    scene.render.resolution_y = tile_h
    cam_obj.data.type = "ORTHO"
    cam_obj.data.ortho_scale = max_span * 1.32

    dist_ortho = 3.0
    elev_angled = math.radians(24.0)

    views = [
        # (label, row, col, camera_offset_dir, ortho_scale_mult)
        ("FRONT VIEW", 0, 0, Vector((0.0, -math.cos(elev_angled), math.sin(elev_angled))), 1.32),
        ("SIDE VIEW",  0, 1, Vector((1.0, 0.0, 0.0)), 1.24),
        ("BACK VIEW",  0, 2, Vector((0.0, math.cos(elev_angled), math.sin(elev_angled))), 1.32),
        ("LEFT VIEW",  1, 0, Vector((-math.cos(elev_angled), 0.0, math.sin(elev_angled))), 1.32),
        ("TOP VIEW",   1, 1, Vector((0.0, 0.0, 1.0)), 1.32),
        ("RIGHT VIEW", 1, 2, Vector((math.cos(elev_angled), 0.0, math.sin(elev_angled))), 1.32),
    ]

    grid_w, grid_h = tile_w * 3, tile_h * 2
    canvas = np.ones((grid_h, grid_w, 4), dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        for label, row, col, dir_vec, scale_mult in views:
            cam_obj.data.ortho_scale = max_span * scale_mult
            pos = center + dir_vec.normalized() * dist_ortho
            point_camera_at(cam_obj, pos, center)
            tmp_path = os.path.join(tmpdir, f"tile_{row}_{col}.png")
            scene.render.filepath = tmp_path
            bpy.ops.render.render(write_still=True)

            img = bpy.data.images.load(tmp_path)
            px = np.array(img.pixels[:], dtype=np.float32).reshape((tile_h, tile_w, 4))
            bpy.data.images.remove(img)

            # Row 0 is top row -> y in [tile_h, 2*tile_h] in Blender bottom-up image
            y0 = (1 - row) * tile_h
            x0 = col * tile_w
            canvas[y0 : y0 + tile_h, x0 : x0 + tile_w, :] = px

            # Crisp label centered near the bottom of each tile
            draw_label_centered(canvas, label, cx=x0 + tile_w // 2, y_bottom=y0 + 24, scale=3)

    # Subtle light-gray 1px grid dividers between tiles
    div_col = np.array([0.88, 0.88, 0.90, 1.0], dtype=np.float32)
    canvas[tile_h - 1 : tile_h + 1, :, :] = div_col
    canvas[:, tile_w - 1 : tile_w + 1, :] = div_col
    canvas[:, 2 * tile_w - 1 : 2 * tile_w + 1, :] = div_col

    out_img = bpy.data.images.new("Turnaround_Grid", width=grid_w, height=grid_h, alpha=False)
    out_img.pixels.foreach_set(canvas.ravel())
    out_img.filepath_raw = OUT_TURNAROUND
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)

    # Clean up temporary preview studio objects so scene stays pristine
    for lobj in lights:
        ldata = lobj.data
        bpy.data.objects.remove(lobj, do_unlink=True)
        bpy.data.lights.remove(ldata)
    cdata = cam_obj.data
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cdata)


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def main() -> None:
    reset_scene()

    # 1. Create exact sRGB materials
    mat_p_upper = create_stylized_material("M_Starfish_Primary_Upper", PALETTE["M_Starfish_Primary_Upper"])
    mat_p_rim = create_stylized_material("M_Starfish_Primary_Rim", PALETTE["M_Starfish_Primary_Rim"])
    mat_s_upper = create_stylized_material("M_Starfish_Secondary_Upper", PALETTE["M_Starfish_Secondary_Upper"])
    mat_s_rim = create_stylized_material("M_Starfish_Secondary_Rim", PALETTE["M_Starfish_Secondary_Rim"])

    # 2. Build pure-quad watertight starfish meshes
    r_tip_primary = 0.455
    h_primary = 0.210
    r_tip_secondary = r_tip_primary * SECONDARY_SCALE
    h_secondary = 0.150

    primary = create_starfish_object(
        "SM_Starfish_Primary",
        r_tip=r_tip_primary,
        height=h_primary,
        mat_upper=mat_p_upper,
        mat_rim=mat_p_rim,
    )
    secondary = create_starfish_object(
        "SM_Starfish_Secondary",
        r_tip=r_tip_secondary,
        height=h_secondary,
        mat_upper=mat_s_upper,
        mat_rim=mat_s_rim,
    )

    # 3. Solve anti-clipping placement, target bounding box, floor alignment & zero transforms
    overlaps, min_gap, dims = solve_layout_and_clearance(primary, secondary)

    # 4. Build clean Root_Starfish_Duo hierarchy at exact Bottom-Center (0, 0, 0)
    root = bpy.data.objects.new("Root_Starfish_Duo", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.25
    root.location = (0.0, 0.0, 0.0)
    root.rotation_euler = (0.0, 0.0, 0.0)
    root.scale = (1.0, 1.0, 1.0)
    bpy.context.collection.objects.link(root)

    for child in (primary, secondary):
        child.parent = root
        child.matrix_parent_inverse = Matrix.Identity(4)

    bpy.context.view_layer.update()

    # 5. Automated QA Gate (fails hard if any metric violates spec)
    run_qa_checks(root, primary, secondary, overlaps, min_gap)

    # 6. Save clean source .blend
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"[SAVED] {OUT_BLEND}")

    # 7. Export glTF 2.0 (.glb, +Y Up)
    bpy.ops.object.select_all(action="DESELECT")
    root.select_set(True)
    primary.select_set(True)
    secondary.select_set(True)
    bpy.context.view_layer.objects.active = root

    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
    )
    print(f"[EXPORTED] {OUT_GLB}")

    # 8. Render studio previews (preview_3_4.png & preview_turnaround.png)
    render_previews(primary, secondary)
    print(f"[RENDERED] {OUT_HERO_34}")
    print(f"[RENDERED] {OUT_TURNAROUND}")
    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
