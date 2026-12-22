"""
Stylized Watermelon Slice (SM_Watermelon_Slice) - Automated Blender 5.x (bpy) Pipeline
Builds watertight quad-dominant 3D mesh, assigns 6 exact sRGB flat unlit materials
(KHR_materials_unlit compatible), runs strict QA checks, renders preview_3_4.png and
preview_turnaround.png (2x3 grid), cleans scene, saves watermelon_slice.blend, and
exports watermelon_slice.glb (+Y Up).
"""

import json
import math
import os
import struct
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector


# ==============================================================================
# 1. CONFIGURATION & EXACT COLOR PALETTE (sRGB)
# ==============================================================================

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_PATH = os.path.join(OUTPUT_DIR, "watermelon_slice.blend")
GLB_PATH = os.path.join(OUTPUT_DIR, "watermelon_slice.glb")
PREVIEW_3_4_PATH = os.path.join(OUTPUT_DIR, "preview_3_4.png")
PREVIEW_TURNAROUND_PATH = os.path.join(OUTPUT_DIR, "preview_turnaround.png")

COLORS_HEX = [
    ("Mat_Main_Red_Flesh", "#EB4E55"),      # 0: Main Red Flesh
    ("Mat_Cut_Edge_Rim", "#F67C82"),        # 1: Cut Edge Rim & Flat Top Cut
    ("Mat_Cream_Pith", "#F1F5DF"),          # 2: Cream Pith
    ("Mat_Outer_Green_Rind", "#4F8E3B"),    # 3: Outer Green Rind
    ("Mat_Dark_Rind_Stripe", "#356826"),    # 4: Dark Rind Stripe (wavy bottom)
    ("Mat_Watermelon_Seed", "#231412"),     # 5: Watermelon Seed (10 seeds)
]

MAT_RED = 0
MAT_RIM = 1
MAT_PITH = 2
MAT_RIND = 3
MAT_STRIPE = 4
MAT_SEED = 5

# Geometry Dimensions (1 unit = 1m, Blender Z-Up, Front = -Y)
WIDTH_X = 0.600
HEIGHT_Z = 0.560
THICK_MAX_Y = 0.160
THICK_TOP_Y = 0.110

# Concentric Circular Arc Parameters
Z_CENTER = 0.635
R_OUT = 0.635
T_RIND = 0.045
T_PITH = 0.032
R_RIND_IN = R_OUT - T_RIND          # 0.590 m
R_PITH_IN = R_RIND_IN - T_PITH      # 0.558 m
R_RIND_FACE_EDGE = 0.617            # Where flat front/back plane transitions into curved bottom rind
R_RIND_LOWER_CURVE = 0.6315         # Intermediate smooth curvature ring on bottom rind

ALPHA = math.asin((WIDTH_X * 0.5) / R_OUT)  # Exact half-angle so outer width == 0.600 m
HALF_W_TOP = (Z_CENTER - HEIGHT_Z) * math.tan(ALPHA)  # ~0.0402 m (Top width ~0.0804 m)

N_ARC = 22  # Bottom arc segments (20-24 required -> 22 gives smooth curve + room for 12-seg seeds)

# Linear Thickness Taper along Z on Front/Back Broad Faces
Z_WIDEST_REF = Z_CENTER - R_RIND_FACE_EDGE  # 0.018 m at center
HALF_THICK_TOP = THICK_TOP_Y * 0.5          # 0.055 m
HALF_THICK_MAX = THICK_MAX_Y * 0.5          # 0.080 m
FACE_SLOPE = (HALF_THICK_MAX - HALF_THICK_TOP) / (HEIGHT_Z - Z_WIDEST_REF)

# Micro-Bevel Parameters
BEVEL_WIDTH = 0.004
BEVEL_SEGMENTS = 2

# Sinusoidal Dark Rind Stripe Parameters (directly in bottom curved rind topology)
STRIPE_CYCLES = 3.5
STRIPE_HALF_W = 0.0245
STRIPE_AMP = 0.0085
STRIPE_W_MOD = 0.0025

# Seed Parameters (5 front + 5 back = 10 seeds)
SEED_LENGTH = 0.056
SEED_HALF_W = 0.0155
SEED_EMBED = 0.0020    # Embedded into red flesh
SEED_PROTRUDE = 0.0030 # Protruding proud of red flesh
SEED_SEGMENTS = 12

SEED_LAYOUT = [
    # Upper row (2 seeds)
    (-0.062, 0.352),
    (+0.062, 0.352),
    # Lower row (3 seeds in gentle arc)
    (-0.136, 0.256),
    (0.000, 0.212),
    (+0.136, 0.256),
]


# ==============================================================================
# 2. COLOR & MATERIAL UTILITIES
# ==============================================================================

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


def create_flat_unlit_material(name: str, hex_str: str) -> bpy.types.Material:
    """Create a pure Flat Unlit material that renders exact sRGB in EEVEE and
    exports KHR_materials_unlit in glTF 2.0 via ShaderNodeBackground."""
    mat = bpy.data.materials.new(name=name)
    rgba = hex_to_linear_rgba(hex_str)
    mat.diffuse_color = rgba

    nt = mat.node_tree
    nt.nodes.clear()

    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = rgba
    bg.inputs["Strength"].default_value = 1.0
    bg.location = (0, 0)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (240, 0)

    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return mat


# ==============================================================================
# 3. SCENE RESET & HELPER MATH
# ==============================================================================

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    # Pure sRGB flat color management (no Filmic/AgX tone curve distortion)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # Pure white unlit world (#FFFFFF)
    world = bpy.data.worlds.new("World_White")
    scene.world = world
    wnt = world.node_tree
    wnt.nodes.clear()
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    wbg.inputs["Strength"].default_value = 1.0
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])


def half_thick_at_z(z: float) -> float:
    return HALF_THICK_TOP + FACE_SLOPE * (HEIGHT_Z - z)


def arc_point(r: float, theta: float):
    x = r * math.sin(theta)
    z = Z_CENTER - r * math.cos(theta)
    return x, z


# ==============================================================================
# 4. WATERMELON BODY MESH BUILDER (QUAD-DOMINANT + WAVY STRIPE + MICRO-BEVEL)
# ==============================================================================

def build_watermelon_body_bmesh() -> bmesh.types.BMesh:
    bm = bmesh.new()

    # Vertex grids indexed by column i in [0..N_ARC]
    # Front broad face rows (from top flat edge down to rind outer face rim):
    #   f_top[i], f_pith_in[i], f_rind_in[i], f_rind_edge[i]
    # Back broad face rows:
    #   b_top[i], b_pith_in[i], b_rind_in[i], b_rind_edge[i]
    # Curved bottom rind intermediate rows across thickness Y:
    #   bot_j1[i] (front lower curve), bot_j2[i] (stripe front),
    #   bot_j3[i] (stripe back),       bot_j4[i] (back lower curve)

    f_top, b_top = [], []
    f_pith_in, b_pith_in = [], []
    f_rind_in, b_rind_in = [], []
    f_rind_edge, b_rind_edge = [], []
    bot_j1, bot_j2, bot_j3, bot_j4 = [], [], [], []

    for i in range(N_ARC + 1):
        u = i / N_ARC
        t = 2.0 * u - 1.0
        theta = t * ALPHA

        # Row 0: Flat top cut edge (Z = HEIGHT_Z)
        x0 = t * HALF_W_TOP
        z0 = HEIGHT_Z
        h0 = half_thick_at_z(z0)
        f_top.append(bm.verts.new((x0, -h0, z0)))
        b_top.append(bm.verts.new((x0, +h0, z0)))

        # Row 1: Red flesh / Cream pith boundary
        x1, z1 = arc_point(R_PITH_IN, theta)
        h1 = half_thick_at_z(z1)
        f_pith_in.append(bm.verts.new((x1, -h1, z1)))
        b_pith_in.append(bm.verts.new((x1, +h1, z1)))

        # Row 2: Cream pith / Green rind boundary
        x2, z2 = arc_point(R_RIND_IN, theta)
        h2 = half_thick_at_z(z2)
        f_rind_in.append(bm.verts.new((x2, -h2, z2)))
        b_rind_in.append(bm.verts.new((x2, +h2, z2)))

        # Row 3: Outer green rind broad-face rim (j = 0 and j = 5)
        x3, z3 = arc_point(R_RIND_FACE_EDGE, theta)
        h3 = half_thick_at_z(z3)
        f_rind_edge.append(bm.verts.new((x3, -h3, z3)))
        b_rind_edge.append(bm.verts.new((x3, +h3, z3)))

        # Curved bottom green rind intermediate curves (j = 1, 2, 3, 4)
        xc, zc = arc_point(R_RIND_LOWER_CURVE, theta)
        hc = h3 * 0.84
        bot_j1.append(bm.verts.new((xc, -hc, zc)))
        bot_j4.append(bm.verts.new((xc, +hc, zc)))

        # Sinusoidal Dark Rind Stripe edges lying directly on R_OUT surface (j = 2, 3)
        xo, zo = arc_point(R_OUT, theta)
        wave_phase = 2.0 * math.pi * STRIPE_CYCLES * u + 0.35
        y_wave_center = STRIPE_AMP * math.sin(wave_phase)
        w_half = STRIPE_HALF_W + STRIPE_W_MOD * math.cos(wave_phase * 1.0)
        y_s_front = y_wave_center - w_half
        y_s_back = y_wave_center + w_half
        bot_j2.append(bm.verts.new((xo, y_s_front, zo)))
        bot_j3.append(bm.verts.new((xo, y_s_back, zo)))

    def make_quad(v0, v1, v2, v3, mat_idx, smooth=False):
        f = bm.faces.new((v0, v1, v2, v3))
        f.material_index = mat_idx
        f.smooth = smooth
        return f

    def make_tri(v0, v1, v2, mat_idx, smooth=False):
        f = bm.faces.new((v0, v1, v2))
        f.material_index = mat_idx
        f.smooth = smooth
        return f

    # ------------------------------------------------------------------
    # Front & Back Broad Faces, Top Cut Face, and Curved Bottom Rind
    # ------------------------------------------------------------------
    for i in range(N_ARC):
        # Front broad face (outward normal ~ -Y)
        make_quad(f_top[i], f_pith_in[i], f_pith_in[i + 1], f_top[i + 1], MAT_RED, False)
        make_quad(f_pith_in[i], f_rind_in[i], f_rind_in[i + 1], f_pith_in[i + 1], MAT_PITH, False)
        make_quad(f_rind_in[i], f_rind_edge[i], f_rind_edge[i + 1], f_rind_in[i + 1], MAT_RIND, False)

        # Back broad face (outward normal ~ +Y)
        make_quad(b_top[i + 1], b_pith_in[i + 1], b_pith_in[i], b_top[i], MAT_RED, False)
        make_quad(b_pith_in[i + 1], b_rind_in[i + 1], b_rind_in[i], b_pith_in[i], MAT_PITH, False)
        make_quad(b_rind_in[i + 1], b_rind_edge[i + 1], b_rind_edge[i], b_rind_in[i], MAT_RIND, False)

        # Flat Top Cut Face (outward normal +Z) -> Cut Edge Rim (#F67C82)
        make_quad(f_top[i], f_top[i + 1], b_top[i + 1], b_top[i], MAT_RIM, False)

        # Curved Bottom Rind (5 longitudinal quad strips across thickness Y, smooth shaded)
        make_quad(f_rind_edge[i], bot_j1[i], bot_j1[i + 1], f_rind_edge[i + 1], MAT_RIND, True)
        make_quad(bot_j1[i], bot_j2[i], bot_j2[i + 1], bot_j1[i + 1], MAT_RIND, True)
        make_quad(bot_j2[i], bot_j3[i], bot_j3[i + 1], bot_j2[i + 1], MAT_STRIPE, True)
        make_quad(bot_j3[i], bot_j4[i], bot_j4[i + 1], bot_j3[i + 1], MAT_RIND, True)
        make_quad(bot_j4[i], b_rind_edge[i], b_rind_edge[i + 1], bot_j4[i + 1], MAT_RIND, True)

    # ------------------------------------------------------------------
    # Left Side Cut Face (i = 0, outward normal pointing -X / downward-left)
    # ------------------------------------------------------------------
    make_quad(b_top[0], b_pith_in[0], f_pith_in[0], f_top[0], MAT_RED, False)
    make_quad(b_pith_in[0], b_rind_in[0], f_rind_in[0], f_pith_in[0], MAT_PITH, False)
    # Transition 2 pith-boundary verts -> 6 bottom rind verts with 0 N-gons (1 quad + 4 tris)
    make_tri(f_rind_in[0], bot_j1[0], f_rind_edge[0], MAT_RIND, False)
    make_tri(f_rind_in[0], bot_j2[0], bot_j1[0], MAT_RIND, False)
    make_quad(f_rind_in[0], b_rind_in[0], bot_j3[0], bot_j2[0], MAT_RIND, False)
    make_tri(b_rind_in[0], bot_j4[0], bot_j3[0], MAT_RIND, False)
    make_tri(b_rind_in[0], b_rind_edge[0], bot_j4[0], MAT_RIND, False)

    # ------------------------------------------------------------------
    # Right Side Cut Face (i = N_ARC, outward normal pointing +X / downward-right)
    # ------------------------------------------------------------------
    k = N_ARC
    make_quad(f_top[k], f_pith_in[k], b_pith_in[k], b_top[k], MAT_RED, False)
    make_quad(f_pith_in[k], f_rind_in[k], b_rind_in[k], b_pith_in[k], MAT_PITH, False)
    make_tri(f_rind_in[k], f_rind_edge[k], bot_j1[k], MAT_RIND, False)
    make_tri(f_rind_in[k], bot_j1[k], bot_j2[k], MAT_RIND, False)
    make_quad(f_rind_in[k], bot_j2[k], bot_j3[k], b_rind_in[k], MAT_RIND, False)
    make_tri(b_rind_in[k], bot_j3[k], bot_j4[k], MAT_RIND, False)
    make_tri(b_rind_in[k], bot_j4[k], b_rind_edge[k], MAT_RIND, False)

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Ensure outward normals before beveling
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # ------------------------------------------------------------------
    # Collect Cut Edges for Micro-Bevel (0.004 m, 2 segments)
    # ------------------------------------------------------------------
    def edge_between(va, vb):
        for e in va.link_edges:
            if e.other_vert(va) == vb:
                return e
        raise RuntimeError("Expected edge not found in base watermelon mesh")

    bevel_edges = []

    # Top cut edges (front & back along the 24 segments)
    for i in range(N_ARC):
        bevel_edges.append(edge_between(f_top[i], f_top[i + 1]))
        bevel_edges.append(edge_between(b_top[i], b_top[i + 1]))

    # Left & Right top corner short edges
    bevel_edges.append(edge_between(f_top[0], b_top[0]))
    bevel_edges.append(edge_between(f_top[N_ARC], b_top[N_ARC]))

    # Left & Right continuous cut edges (Red + Pith + Rind on Front and Back)
    for idx in (0, N_ARC):
        bevel_edges.append(edge_between(f_top[idx], f_pith_in[idx]))
        bevel_edges.append(edge_between(f_pith_in[idx], f_rind_in[idx]))
        bevel_edges.append(edge_between(f_rind_in[idx], f_rind_edge[idx]))

        bevel_edges.append(edge_between(b_top[idx], b_pith_in[idx]))
        bevel_edges.append(edge_between(b_pith_in[idx], b_rind_in[idx]))
        bevel_edges.append(edge_between(b_rind_in[idx], b_rind_edge[idx]))

    bevel_edges = list(set(bevel_edges))

    ret = bmesh.ops.bevel(
        bm,
        geom=bevel_edges,
        offset=BEVEL_WIDTH,
        offset_type="OFFSET",
        segments=BEVEL_SEGMENTS,
        profile=0.5,
        affect="EDGES",
        clamp_overlap=True,
    )

    # Assign Material IDs accurately to newly created bevel faces
    for f in ret["faces"]:
        c = f.calc_center_median()
        r = math.hypot(c.x, Z_CENTER - c.z)
        if r <= R_PITH_IN + 0.0005:
            f.material_index = MAT_RIM
            f.smooth = False
        elif r <= R_RIND_IN + 0.0005:
            f.material_index = MAT_PITH
            f.smooth = False
        else:
            f.material_index = MAT_RIND
            f.smooth = False

    # Eliminate any N-gons that bevel termination at bottom rind corners may create
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons, quad_method="BEAUTY", ngon_method="BEAUTY")

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


# ==============================================================================
# 5. WATERMELON SEEDS BUILDER (10 WATERTIGHT TEARDROP SEEDS, NORMAL-ALIGNED)
# ==============================================================================

def teardrop_2d_ring(n_seg: int, length: float, half_w: float):
    """Return n_seg 2D points (u, v) for a stylized rounded teardrop pointing +v."""
    raw = []
    max_u = 0.0
    for k in range(n_seg):
        phi = 2.0 * math.pi * k / n_seg
        # Rounded base at phi = pi (v = -1), pointed apex at phi = 0 (v = +1)
        v_raw = math.cos(phi)
        u_raw = math.sin(phi) * ((0.5 * (1.0 - math.cos(phi))) ** 0.35)
        max_u = max(max_u, abs(u_raw))
        raw.append((u_raw, v_raw))

    pts = []
    for u_raw, v_raw in raw:
        u = (u_raw / max_u) * half_w
        v = v_raw * (length * 0.5)
        pts.append((u, v))
    return pts


def add_seed_to_bmesh(bm: bmesh.types.BMesh, seed_x: float, seed_z: float, face_sign: float):
    """
    Build one watertight quad-dominant 3D teardrop seed on the slanted broad face.
    face_sign = -1.0 for Front face (-Y), +1.0 for Back face (+Y).
    Aligned strictly to the outward surface normal of the slanted broad face:
      - Embedded SEED_EMBED (0.002 m) inside red flesh
      - Protruding SEED_PROTRUDE (0.003 m) outside red flesh
    """
    # Exact point on slanted broad face plane
    h_face = half_thick_at_z(seed_z)
    p_surface = Vector((seed_x, face_sign * h_face, seed_z))

    # Exact outward normal of the slanted broad face
    # Front face: y = -half_thick(z) = -(H_TOP + FACE_SLOPE*(HEIGHT_Z - z))
    # => y - FACE_SLOPE*z = const => outward normal points (-Y, +Z) = normalize(0, -1, +FACE_SLOPE)
    # Back face:  y = +half_thick(z)
    # => y + FACE_SLOPE*z = const => outward normal points (+Y, +Z) = normalize(0, +1, +FACE_SLOPE)
    n_out = Vector((0.0, face_sign, FACE_SLOPE)).normalized()

    # In-plane seed "up" direction pointing radially toward virtual apex (0, Z_CENTER)
    # Projected onto the slanted face plane (orthogonal to n_out)
    radial_vec = Vector((-seed_x, 0.0, Z_CENTER - seed_z))
    v_axis = (radial_vec - radial_vec.dot(n_out) * n_out).normalized()
    u_axis = v_axis.cross(n_out).normalized()

    def to_world(u: float, v: float, n: float) -> Vector:
        return p_surface + u * u_axis + v * v_axis + n * n_out

    base_2d = teardrop_2d_ring(SEED_SEGMENTS, SEED_LENGTH, SEED_HALF_W)

    # 3 concentric rings along normal axis:
    # Ring 0: embedded inside flesh (n = -0.0020 m)
    # Ring 1: outer rim above flesh (n = +0.0014 m)
    # Ring 2: inner beveled dome top (n = +0.0030 m)
    r0 = [bm.verts.new(to_world(u * 0.94, v * 0.94, -SEED_EMBED)) for (u, v) in base_2d]
    r1 = [bm.verts.new(to_world(u * 1.00, v * 1.00, +0.0014)) for (u, v) in base_2d]
    r2 = [bm.verts.new(to_world(u * 0.56, v * 0.56, +SEED_PROTRUDE)) for (u, v) in base_2d]

    n = SEED_SEGMENTS
    new_faces = []

    # Side walls (Ring 0 -> Ring 1) and Protruding Bevel Dome (Ring 1 -> Ring 2)
    for k in range(n):
        kn = (k + 1) % n
        f1 = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
        f2 = bm.faces.new((r1[k], r1[kn], r2[kn], r2[k]))
        new_faces.extend([f1, f2])

    # Quad-dominant cap helper for even n_seg (n = 10 -> 2 end tris + 3 middle quads, 0 N-gons)
    def cap_ring(ring, reverse=False):
        half = n // 2  # 5
        # Tip triangle at k = 0: (0, 1, n-1)
        verts_tip = (ring[0], ring[1], ring[n - 1])
        new_faces.append(bm.faces.new(verts_tip[::-1] if reverse else verts_tip))
        # Middle quads: (k, k+1, n-k-1, n-k) for k = 1 .. half-2
        for k in range(1, half - 1):
            qv = (ring[k], ring[k + 1], ring[n - k - 1], ring[n - k])
            new_faces.append(bm.faces.new(qv[::-1] if reverse else qv))
        # Base triangle at k = half: (half-1, half, half+1)
        verts_base = (ring[half - 1], ring[half], ring[half + 1])
        new_faces.append(bm.faces.new(verts_base[::-1] if reverse else verts_base))

    # Front cap on Ring 2, Back embedded cap on Ring 0
    cap_ring(r2, reverse=False)
    cap_ring(r0, reverse=True)

    for f in new_faces:
        f.material_index = MAT_SEED
        f.smooth = True

    # Ensure strictly outward normals for this seed shell
    bmesh.ops.recalc_face_normals(bm, faces=new_faces)


# ==============================================================================
# 6. COLLISION CONVEX HULL (UCX_Watermelon_Slice)
# ==============================================================================

def create_collision_mesh(name: str, parent_obj: bpy.types.Object) -> bpy.types.Object:
    """Create a clean low-poly 12-face convex hull collision mesh matching the slice."""
    bm = bmesh.new()

    # 5 sample angles along the outer bottom arc + 2 top flat corners -> clean convex wedge
    sample_thetas = [-ALPHA, -ALPHA * 0.5, 0.0, +ALPHA * 0.5, +ALPHA]
    pts = []
    # Top flat cut corners
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            pts.append(bm.verts.new((sx * HALF_W_TOP, sy * HALF_THICK_TOP, HEIGHT_Z)))
    # Outer bottom arc corners (at max thickness & bottom contact)
    for th in sample_thetas:
        x, z = arc_point(R_OUT, th)
        h = min(HALF_THICK_MAX, half_thick_at_z(z))
        pts.append(bm.verts.new((x, -h, z)))
        pts.append(bm.verts.new((x, +h, z)))

    res = bmesh.ops.convex_hull(bm, input=pts)
    # Remove any interior verts not part of hull
    hull_geom = set(res["geom"])
    unused_verts = [v for v in bm.verts if v not in hull_geom]
    if unused_verts:
        bmesh.ops.delete(bm, geom=unused_verts, context="VERTS")

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent_obj
    obj.display_type = "WIRE"
    obj.hide_render = True
    obj.hide_viewport = False
    return obj


# ==============================================================================
# 7. QA VERIFICATION ENGINE
# ==============================================================================

def split_connected_shells(bm: bmesh.types.BMesh):
    """Return list of face lists, one per connected mesh island."""
    visited = set()
    shells = []
    for f in bm.faces:
        if f in visited:
            continue
        stack = [f]
        shell = []
        visited.add(f)
        while stack:
            cur = stack.pop()
            shell.append(cur)
            for e in cur.edges:
                for lf in e.link_faces:
                    if lf not in visited:
                        visited.add(lf)
                        stack.append(lf)
        shells.append(shell)
    return shells


def shell_signed_volume(faces) -> float:
    """Compute signed volume of a closed mesh island (positive => outward normals)."""
    vol = 0.0
    for f in faces:
        verts = f.verts
        v0 = verts[0].co
        for i in range(1, len(verts) - 1):
            v1 = verts[i].co
            v2 = verts[i + 1].co
            vol += v0.dot(v1.cross(v2)) / 6.0
    return vol


def run_qa_checks(obj: bpy.types.Object) -> dict:
    """Run Merge by Distance + full topological, normal, bounds, and polycount QA."""
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)

    # Step 1: Merge by Distance (0.0001 m)
    verts_before = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
    verts_after = len(bm.verts)

    # Recalculate outward normals
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Topology metrics
    non_manifold_edges = [e for e in bm.edges if not e.is_manifold]
    boundary_edges = [e for e in bm.edges if e.is_boundary]
    loose_verts = [v for v in bm.verts if len(v.link_edges) == 0]
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    zero_area_faces = [f for f in bm.faces if f.calc_area() < 1e-10]

    # Triangle count & Quad count
    tri_count = sum(len(f.verts) - 2 for f in bm.faces)
    quad_count = sum(1 for f in bm.faces if len(f.verts) == 4)
    pure_tri_count = sum(1 for f in bm.faces if len(f.verts) == 3)

    # Connected shell outward normal verification (1 body + 10 seeds = 11 shells)
    shells = split_connected_shells(bm)
    shell_volumes = [shell_signed_volume(sh) for sh in shells]
    flipped_shells = [i for i, vol in enumerate(shell_volumes) if vol <= 0.0]

    # Material slot usage check
    used_mats = sorted(set(f.material_index for f in bm.faces))

    # Bounding box check
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    bbox = {
        "min": (min(xs), min(ys), min(zs)),
        "max": (max(xs), max(ys), max(zs)),
        "size": (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)),
    }

    # Write cleaned bmesh back to object
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    report = {
        "verts_before_merge": verts_before,
        "verts_after_merge": verts_after,
        "faces": len(mesh.polygons),
        "quads": quad_count,
        "tris_only": pure_tri_count,
        "total_triangles": tri_count,
        "non_manifold_edges": len(non_manifold_edges),
        "boundary_edges": len(boundary_edges),
        "loose_verts": len(loose_verts),
        "ngons": len(ngons),
        "zero_area_faces": len(zero_area_faces),
        "connected_shells": len(shells),
        "flipped_shells": len(flipped_shells),
        "used_material_indices": used_mats,
        "bbox": bbox,
        "location": tuple(obj.location),
        "rotation": tuple(obj.rotation_euler),
        "scale": tuple(obj.scale),
    }

    print("\n================ QA VERIFICATION REPORT ================")
    print(f"Vertices (before -> after merge 0.0001m): {verts_before} -> {verts_after}")
    print(f"Polygons: {report['faces']} (Quads: {quad_count}, Tris: {pure_tri_count}, N-gons: {report['ngons']})")
    print(f"Total Triangles: {tri_count} (Target: 800 - 1,500)")
    print(f"Non-manifold edges: {report['non_manifold_edges']} | Boundary edges: {report['boundary_edges']}")
    print(f"Loose verts: {report['loose_verts']} | Zero-area faces: {report['zero_area_faces']}")
    print(f"Connected watertight shells: {report['connected_shells']} (Expected: 11 = 1 body + 10 seeds)")
    print(f"Flipped shells (signed vol <= 0): {report['flipped_shells']}")
    print(f"Material slots used: {used_mats} (Expected: [0, 1, 2, 3, 4, 5])")
    print(f"BBox Min (X,Y,Z): ({bbox['min'][0]:.4f}, {bbox['min'][1]:.4f}, {bbox['min'][2]:.4f})")
    print(f"BBox Max (X,Y,Z): ({bbox['max'][0]:.4f}, {bbox['max'][1]:.4f}, {bbox['max'][2]:.4f})")
    print(f"BBox Size (W,D,H): ({bbox['size'][0]:.4f}m, {bbox['size'][1]:.4f}m, {bbox['size'][2]:.4f}m)")
    print(f"Transform Loc/Rot/Scale: {report['location']} / {report['rotation']} / {report['scale']}")
    print("========================================================\n")

    # Strict QA Assertions
    assert report["non_manifold_edges"] == 0, f"Non-manifold edges found: {report['non_manifold_edges']}"
    assert report["boundary_edges"] == 0, f"Open boundary edges found: {report['boundary_edges']}"
    assert report["loose_verts"] == 0, f"Loose vertices found: {report['loose_verts']}"
    assert report["ngons"] == 0, f"N-gons found: {report['ngons']}"
    assert report["zero_area_faces"] == 0, f"Zero-area faces found: {report['zero_area_faces']}"
    assert report["flipped_shells"] == 0, f"Flipped normal shells found: {report['flipped_shells']}"
    assert report["connected_shells"] == 11, f"Expected 11 shells (body+10 seeds), got {report['connected_shells']}"
    assert 800 <= tri_count <= 1500, f"Polycount {tri_count} outside target 800..1500!"
    assert used_mats == [0, 1, 2, 3, 4, 5], f"Missing material slots: {used_mats}"
    assert abs(bbox["min"][2]) < 1e-5, f"Bottom contact Z is not 0.0: {bbox['min'][2]}"
    assert abs(bbox["size"][0] - 0.600) < 0.005, f"Width X mismatch: {bbox['size'][0]}"
    assert abs(bbox["size"][2] - 0.560) < 0.005, f"Height Z mismatch: {bbox['size'][2]}"
    assert abs(bbox["size"][1] - 0.160) < 0.005, f"Depth Y mismatch: {bbox['size'][1]}"

    return report


# ==============================================================================
# 8. PREVIEW RENDERING (preview_3_4.png & 2x3 preview_turnaround.png)
# ==============================================================================

def aim_camera(cam_obj: bpy.types.Object, location: Vector, target: Vector):
    cam_obj.location = location
    direction = target - location
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()


def configure_render_engine(res_x: int, res_y: int):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.dither_intensity = 0.0
    scene.render.film_transparent = False


def render_to_numpy(cam_obj: bpy.types.Object, temp_path: str) -> np.ndarray:
    scene = bpy.context.scene
    scene.camera = cam_obj
    scene.render.filepath = temp_path
    bpy.ops.render.render(write_still=True)

    img = bpy.data.images.load(temp_path)
    w, h = img.size
    arr = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
    bpy.data.images.remove(img)
    return arr


def render_previews():
    scene = bpy.context.scene

    cam_data = bpy.data.cameras.new("Temp_Preview_Cam")
    cam_obj = bpy.data.objects.new("Temp_Preview_Cam", cam_data)
    scene.collection.objects.link(cam_obj)

    # ------------------------------------------------------------------
    # 1) Render preview_3_4.png (1024x1024, crisp 3/4 view matching ref/anh1.jpg)
    # ------------------------------------------------------------------
    configure_render_engine(1024, 1024)
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 0.78
    az = math.radians(-33.0)
    el = math.radians(17.0)
    dist = 2.0
    target_34 = Vector((0.0, 0.0, 0.275))
    cam_pos_34 = target_34 + Vector((
        dist * math.cos(el) * math.sin(az),
        -dist * math.cos(el) * math.cos(az),
        dist * math.sin(el),
    ))
    aim_camera(cam_obj, cam_pos_34, target_34)
    scene.camera = cam_obj
    scene.render.filepath = PREVIEW_3_4_PATH
    bpy.ops.render.render(write_still=True)
    print(f"Rendered 3/4 preview: {PREVIEW_3_4_PATH}")

    # ------------------------------------------------------------------
    # 2) Render 6 views and composite 2x3 grid preview_turnaround.png (1920x1280)
    #    Row 1 (top):    Front, Side, 3/4
    #    Row 2 (bottom): Back,  Bottom, Top
    # ------------------------------------------------------------------
    cell_w, cell_h = 640, 640
    configure_render_engine(cell_w, cell_h)
    cam_data.type = "ORTHO"

    views = [
        # (name, row_from_top, col, cam_pos, target, ortho_scale)
        ("Front",  0, 0, Vector((0.0, -2.0, 0.28)), Vector((0.0, 0.0, 0.28)), 0.76),
        ("Side",   0, 1, Vector((-2.0, 0.0, 0.28)), Vector((0.0, 0.0, 0.28)), 0.76),
        ("3_4",    0, 2, cam_pos_34, target_34, 0.78),
        ("Back",   1, 0, Vector((0.0, +2.0, 0.28)), Vector((0.0, 0.0, 0.28)), 0.76),
        # Bottom view angled steeply from front-below matching ref/anh2.jpg bottom-center
        (
            "Bottom", 1, 1,
            Vector((0.0, -2.0 * math.cos(math.radians(65.0)), 0.14 - 2.0 * math.sin(math.radians(65.0)))),
            Vector((0.0, 0.0, 0.14)),
            0.76,
        ),
        # Top view angled steeply from front-above matching ref/anh2.jpg bottom-right
        (
            "Top", 1, 2,
            Vector((0.0, -2.0 * math.cos(math.radians(72.0)), 0.30 + 2.0 * math.sin(math.radians(72.0)))),
            Vector((0.0, 0.0, 0.30)),
            0.76,
        ),
    ]

    grid_w = cell_w * 3
    grid_h = cell_h * 2
    canvas = np.ones((grid_h, grid_w, 4), dtype=np.float32)

    temp_tile = os.path.join(OUTPUT_DIR, "_tmp_tile.png")
    try:
        for name, row_top, col, pos, tgt, oscale in views:
            cam_data.ortho_scale = oscale
            aim_camera(cam_obj, pos, tgt)
            tile = render_to_numpy(cam_obj, temp_tile)
            # Blender image pixels are bottom-to-top (row 0 at bottom)
            y0 = (1 - row_top) * cell_h
            x0 = col * cell_w
            canvas[y0:y0 + cell_h, x0:x0 + cell_w, :] = tile
            print(f"Rendered turnaround tile: {name}")
    finally:
        if os.path.exists(temp_tile):
            os.remove(temp_tile)

    out_img = bpy.data.images.new("Turnaround_Composite", width=grid_w, height=grid_h, alpha=False)
    out_img.pixels[:] = canvas.ravel()
    out_img.filepath_raw = PREVIEW_TURNAROUND_PATH
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)
    print(f"Saved 2x3 turnaround preview: {PREVIEW_TURNAROUND_PATH}")

    # Verify exact 6 HEX colors + pure white background exist in rendered turnaround
    verify_rendered_hex_colors(PREVIEW_TURNAROUND_PATH)

    # Clean up temporary preview camera completely before saving .blend / exporting .glb
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data, do_unlink=True)


def verify_rendered_hex_colors(image_path: str):
    """Audit rendered PNG pixel values against the 6 exact sRGB HEX colors + #FFFFFF."""
    img = bpy.data.images.load(image_path)
    w, h = img.size
    # Blender's img.pixels for 8-bit sRGB PNG returns sRGB floats in [0, 1] directly
    arr = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))[:, :, :3]
    bpy.data.images.remove(img)

    rgb8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.int32)

    print("\n================ RENDER PIXEL COLOR AUDIT ================")
    targets = list(COLORS_HEX) + [("Background_White", "#FFFFFF")]
    for name, hx in targets:
        hh = hx.lstrip("#")
        tr, tg, tb = int(hh[0:2], 16), int(hh[2:4], 16), int(hh[4:6], 16)
        diff = np.abs(rgb8[:, :, 0] - tr) + np.abs(rgb8[:, :, 1] - tg) + np.abs(rgb8[:, :, 2] - tb)
        exact_px = int(np.sum(diff == 0))
        print(f"{name:22s} {hx} -> exact 0-error pixels: {exact_px:,}")
        assert exact_px > 500, f"Color {name} ({hx}) missing or inaccurate in rendered preview!"
    print("==========================================================\n")


# ==============================================================================
# 9. GLB BINARY VERIFICATION
# ==============================================================================

def verify_glb(glb_path: str):
    with open(glb_path, "rb") as f:
        magic, version, length = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF", f"Invalid GLB magic: {magic}"
        assert version == 2, f"Expected glTF 2.0, got {version}"
        chunk_len, chunk_type = struct.unpack("<I4s", f.read(8))
        assert chunk_type == b"JSON", "First GLB chunk is not JSON"
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))

    mats = gltf.get("materials", [])
    ext_used = gltf.get("extensionsUsed", [])
    nodes = [n.get("name") for n in gltf.get("nodes", [])]
    meshes = [m.get("name") for m in gltf.get("meshes", [])]

    # Check +Y Up bounding box across ALL POSITION accessors of SM_Watermelon_Slice
    pos_acc_indices = set()
    for m in gltf.get("meshes", []):
        for prim in m.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is not None:
                pos_acc_indices.add(pos_idx)

    accessors = gltf.get("accessors", [])
    pos_mins = [accessors[i]["min"] for i in pos_acc_indices if "min" in accessors[i]]
    pos_maxs = [accessors[i]["max"] for i in pos_acc_indices if "max" in accessors[i]]

    print("\n================ GLB VERIFICATION REPORT ================")
    print(f"File: {glb_path} ({os.path.getsize(glb_path):,} bytes)")
    print(f"glTF Version: {version} | Extensions Used: {ext_used}")
    print(f"Nodes: {nodes}")
    print(f"Meshes: {meshes}")
    print(f"Materials ({len(mats)}): {[m.get('name') for m in mats]}")
    unlit_count = sum(1 for m in mats if "KHR_materials_unlit" in m.get("extensions", {}))
    print(f"Materials with KHR_materials_unlit: {unlit_count}/{len(mats)}")
    if pos_mins:
        mn = [min(p[i] for p in pos_mins) for i in range(3)]
        mx = [max(p[i] for p in pos_maxs) for i in range(3)]
        sz = [mx[i] - mn[i] for i in range(3)]
        print(f"glTF +Y Up Bounds Min: ({mn[0]:.4f}, {mn[1]:.4f}, {mn[2]:.4f})")
        print(f"glTF +Y Up Bounds Max: ({mx[0]:.4f}, {mx[1]:.4f}, {mx[2]:.4f})")
        print(f"glTF +Y Up Size (X,Y,Z): ({sz[0]:.4f}m, {sz[1]:.4f}m, {sz[2]:.4f}m)")
        assert abs(mn[1]) < 1e-4, f"GLB bottom min Y is not 0.0: {mn[1]}"
        assert abs(sz[0] - 0.600) < 0.005, f"GLB width X mismatch: {sz[0]}"
        assert abs(sz[1] - 0.560) < 0.005, f"GLB height Y mismatch: {sz[1]}"
        assert abs(sz[2] - 0.160) < 0.005, f"GLB depth Z mismatch: {sz[2]}"
    print("=========================================================\n")

    assert len(mats) == 6, f"Expected 6 materials in GLB, found {len(mats)}"
    assert unlit_count == 6, f"Expected all 6 materials to have KHR_materials_unlit, got {unlit_count}"
    assert "Root_Watermelon_Slice" in nodes, "Missing Root_Watermelon_Slice node in GLB"
    assert "SM_Watermelon_Slice" in nodes, "Missing SM_Watermelon_Slice node in GLB"


# ==============================================================================
# 10. MAIN PIPELINE EXECUTION
# ==============================================================================

def main():
    clear_scene()

    # 1. Create exact 6 flat unlit materials
    materials = [create_flat_unlit_material(name, hx) for name, hx in COLORS_HEX]

    # 2. Build main watermelon body + 10 normal-aligned teardrop seeds
    bm = build_watermelon_body_bmesh()
    for sx, sz in SEED_LAYOUT:
        add_seed_to_bmesh(bm, sx, sz, face_sign=-1.0)  # Front 5 seeds
        add_seed_to_bmesh(bm, sx, sz, face_sign=+1.0)  # Back 5 seeds

    # Create SM_Watermelon_Slice mesh object
    mesh = bpy.data.meshes.new("SM_Watermelon_Slice")
    bm.to_mesh(mesh)
    bm.free()

    for mat in materials:
        mesh.materials.append(mat)

    # 3. Create Hierarchy: Root_Watermelon_Slice -> SM_Watermelon_Slice & UCX_Watermelon_Slice
    root_obj = bpy.data.objects.new("Root_Watermelon_Slice", None)
    root_obj.empty_display_type = "PLAIN_AXES"
    root_obj.empty_display_size = 0.15
    root_obj.location = (0.0, 0.0, 0.0)
    root_obj.rotation_euler = (0.0, 0.0, 0.0)
    root_obj.scale = (1.0, 1.0, 1.0)
    bpy.context.scene.collection.objects.link(root_obj)

    slice_obj = bpy.data.objects.new("SM_Watermelon_Slice", mesh)
    bpy.context.scene.collection.objects.link(slice_obj)
    slice_obj.parent = root_obj
    slice_obj.location = (0.0, 0.0, 0.0)
    slice_obj.rotation_euler = (0.0, 0.0, 0.0)
    slice_obj.scale = (1.0, 1.0, 1.0)

    # Apply All Transforms explicitly
    bpy.context.view_layer.objects.active = slice_obj
    slice_obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    slice_obj.select_set(False)

    # Create optional collision convex hull (hidden in render)
    ucx_obj = create_collision_mesh("UCX_Watermelon_Slice", root_obj)

    # 4. Run strict QA verification on SM_Watermelon_Slice
    run_qa_checks(slice_obj)

    # 5. Render preview_3_4.png & preview_turnaround.png (UCX hidden from render)
    render_previews()

    # 6. Verify clean scene (only Root, SM, UCX - no cameras, lights, or ground planes)
    remaining_objs = sorted(o.name for o in bpy.data.objects)
    print(f"Final clean scene objects: {remaining_objs}")
    assert remaining_objs == [
        "Root_Watermelon_Slice",
        "SM_Watermelon_Slice",
        "UCX_Watermelon_Slice",
    ], f"Unexpected objects left in scene: {remaining_objs}"

    # 7. Save clean watermelon_slice.blend
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"Saved Blender file: {BLEND_PATH}")

    # 8. Export watermelon_slice.glb (glTF 2.0 Binary, +Y Up, renderable objects only)
    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format="GLB",
        use_renderable=True,
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
        export_normals=True,
        export_cameras=False,
        export_lights=False,
    )
    print(f"Exported glTF 2.0 binary: {GLB_PATH}")

    # 9. Verify exported GLB binary structure
    verify_glb(GLB_PATH)
    print("PIPELINE COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
