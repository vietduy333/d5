r"""
Stylized Flip-Flop 3D Pipeline for Blender 5.3+ (Python / bpy)
Builds SM_FlipFlop_Right, mirrors & fixes normals for SM_FlipFlop_Left,
creates UCX colliders, runs automated QA checks, renders 2x3 turnaround and
1024x1024 3/4 previews, saves clean flip_flop.blend, and exports flip_flop.glb.

Run via:
  "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python-exit-code 1 --python "d:\down\dep\build_flip_flop.py"
"""

import json
import math
import os
import struct
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

# ==============================================================================
# CONFIGURATION & EXACT PALETTE (sRGB HEX)
# ==============================================================================
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_PATH = os.path.join(OUTPUT_DIR, "flip_flop.blend")
GLB_PATH = os.path.join(OUTPUT_DIR, "flip_flop.glb")
PREVIEW_3_4_PATH = os.path.join(OUTPUT_DIR, "preview_3_4.png")
PREVIEW_TURNAROUND_PATH = os.path.join(OUTPUT_DIR, "preview_turnaround.png")

# Optional QA pair preview path via env var (keeps workspace clean)
PAIR_QA_PATH = os.environ.get("FLIPFLOP_PAIR_QA_PATH", "")

PALETTE_HEX = {
    "Mat_Turquoise_Stripe": "#12B7C4",  # Turquoise Stripe
    "Mat_Azure_Stripe": "#1782CF",      # Azure Blue Stripe
    "Mat_Royal_Stripe": "#1B4EB5",      # Royal Blue Stripe
    "Mat_Cream_YStrap": "#F4E8AD",      # Cream Y-Strap
    "Mat_Golden_SoleRim": "#E89E3C",    # Golden Sole Rim
    "Mat_Amber_BottomSole": "#C67A27",  # Amber Bottom Sole
}

# Dimensions (meters, 1 unit = 1m)
SOLE_LENGTH = 0.260          # Y_b: -0.130 (toe) .. +0.130 (heel)
SOLE_MAX_WIDTH = 0.110       # Ball of foot max width
SOLE_HEIGHT = 0.025          # Total sole thickness
AMBER_HEIGHT = 0.006         # Bottom amber layer height
BEVEL_SIZE = 0.002           # 2-segment micro-bevel (0.002m)
TOP_RIM_WIDTH = 0.0040       # Thin golden rim hugging footbed
PERIMETER_SEGMENTS = 40      # Evenly spaced quad loop (8 toe + 8 heel + 12 med + 12 lat)

# Diagonal stripes (26 deg; u increases from heel -> toe, lower on +X medial, higher on -X lateral)
STRIPE_ANGLE_DEG = 26.0
# (u_upper_bound, material_name) ordered from heel (-u) to toe (+u)
STRIPE_BANDS = [
    (-0.100, "Mat_Royal_Stripe"),      # Heel tip accent
    (-0.070, "Mat_Azure_Stripe"),      # Lower heel
    (-0.044, "Mat_Turquoise_Stripe"),  # Upper heel
    (-0.008, "Mat_Azure_Stripe"),      # Lower arch
    (0.026,  "Mat_Turquoise_Stripe"),  # Mid-arch / side strap anchor zone
    (0.068,  "Mat_Royal_Stripe"),      # Wide central-front band under Y-strap
    (0.100,  "Mat_Turquoise_Stripe"),  # Forefoot / toe post band
    (1.000,  "Mat_Azure_Stripe"),      # Toe tip cap
]


# ==============================================================================
# COLOR UTILITIES (Exact sRGB <-> Linear IEC 61966-2-1)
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


# ==============================================================================
# SCENE & MATERIALS SETUP
# ==============================================================================
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    # Blender 5.3: Use Standard view transform so exact sRGB HEX colors & #FFFFFF render accurately
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.sequencer_colorspace_settings.name = "sRGB"

    # EEVEE flat/unlit clean render settings
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    if hasattr(scene.eevee, "use_shadows"):
        scene.eevee.use_shadows = False
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 32

    # Pure #FFFFFF world background
    world = bpy.data.worlds.new("World_White")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def create_flat_unlit_material(name: str, hex_color: str) -> bpy.types.Material:
    """
    Create a flat unlit material using the official Blender glTF LightPath trick:
      LightPath [Is Camera Ray] -> Mix Shader [Factor]
      Shader 1: Principled BSDF (Metallic=0, Roughness=1, Specular=0, BaseColor=linear)
      Shader 2: Emission (Color=linear, Strength=1.0)
    This renders 100% flat exact sRGB HEX in EEVEE (no shadows/shading/bounce)
    AND exports KHR_materials_unlit with exact baseColorFactor in Blender 5.3 glTF 2.0.
    """
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    mat.use_backface_culling = True

    rgba = hex_to_linear_rgba(hex_color)
    mat.diffuse_color = rgba

    nt = mat.node_tree
    nt.nodes.clear()

    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (-400, 220)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (-400, -40)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 1.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.0

    emis = nt.nodes.new("ShaderNodeEmission")
    emis.location = (-400, -300)
    emis.inputs["Color"].default_value = rgba
    emis.inputs["Strength"].default_value = 1.0

    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (-80, 0)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (180, 0)

    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    return mat


def create_all_materials():
    mats = {}
    for name, hx in PALETTE_HEX.items():
        mats[name] = create_flat_unlit_material(name, hx)
    return mats


# ==============================================================================
# ASYMMETRIC RIGHT-FOOT CONTOUR (Blender Z-Up: -Y = Toe, +Y = Heel, +X = Medial)
# ==============================================================================
def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0 + 1e-12)))
    return t * t * (3.0 - 2.0 * t)


def evaluate_raw_foot_outline(num_samples: int = 512):
    """
    Smooth chubby stylized right-foot flip-flop contour matching anh1.jpg & anh2.jpg:
    Built from plump circular toe & heel caps joined by smooth medial/lateral waist curves,
    plus gentle big-toe asymmetry so both Toe & Heel are broad, round semicircles (zero pointiness).
    Returns normalized list of (x, y) CCW points when viewed from +Z.
    """
    # Build piecewise C1/C2 rounded stadium in CCW order:
    #   1) Toe semicircular arc:   angle from -pi/2 (-X) through 0 (-Y) to +pi/2 (+X)
    #   2) Medial side (+X):       y from y_toe_c -> y_heel_c (gentle inward arch waist)
    #   3) Heel semicircular arc:  angle from +pi/2 (+X) through pi (+Y) to 3*pi/2 (-X)
    #   4) Lateral side (-X):      y from y_heel_c -> y_toe_c (smooth fuller outer edge)
    r_toe = 0.0535
    y_toe_c = -0.0765  # toe apex at y = -0.130
    r_heel = 0.0410
    y_heel_c = 0.0890  # heel apex at y = +0.130

    n_arc = num_samples // 4
    n_side = num_samples // 4
    raw = []

    # 1) Toe arc: alpha in [0, pi] -> x = -r_toe * cos(alpha), y = y_toe_c - r_toe * sin(alpha)
    #    alpha=0 -> (-r_toe, y_toe_c), alpha=pi/2 -> (0, -0.130), alpha=pi -> (+r_toe, y_toe_c)
    for i in range(n_arc):
        a = math.pi * (i / n_arc)
        x = -r_toe * math.cos(a)
        y = y_toe_c - r_toe * math.sin(a)
        raw.append(Vector((x, y)))

    # 2) Medial (+X) side: y from y_toe_c -> y_heel_c
    for i in range(n_side):
        t = i / n_side
        y = y_toe_c + t * (y_heel_c - y_toe_c)
        # Smooth Hermite transition from r_toe to r_heel + gentle medial arch indent
        h = t * t * (3.0 - 2.0 * t)
        x_base = r_toe * (1.0 - h) + r_heel * h
        # Gentle medial arch concave curve centered around t ~ 0.56 (waist)
        arch_dip = -0.0085 * (math.sin(math.pi * t) ** 1.6) * math.exp(-((t - 0.58) / 0.34) ** 2)
        # Slight ball fullness near t ~ 0.12
        ball_add = 0.0018 * math.exp(-((t - 0.12) / 0.18) ** 2)
        raw.append(Vector((x_base + arch_dip + ball_add, y)))

    # 3) Heel arc: alpha in [0, pi] -> x = +r_heel * cos(alpha), y = y_heel_c + r_heel * sin(alpha)
    #    alpha=0 -> (+r_heel, y_heel_c), alpha=pi/2 -> (0, +0.130), alpha=pi -> (-r_heel, y_heel_c)
    for i in range(n_arc):
        a = math.pi * (i / n_arc)
        x = r_heel * math.cos(a)
        y = y_heel_c + r_heel * math.sin(a)
        raw.append(Vector((x, y)))

    # 4) Lateral (-X) side: y from y_heel_c -> y_toe_c
    for i in range(n_side):
        t = i / n_side  # 0 at heel, 1 at toe
        y = y_heel_c + t * (y_toe_c - y_heel_c)
        h = t * t * (3.0 - 2.0 * t)
        x_mag = r_heel * (1.0 - h) + r_toe * h
        # Very subtle lateral waist curve (much shallower than medial arch)
        lat_dip = -0.0032 * (math.sin(math.pi * t) ** 1.5) * math.exp(-((t - 0.38) / 0.36) ** 2)
        # Subtle fuller outer ball
        outer_ball = 0.0022 * math.exp(-((t - 0.78) / 0.24) ** 2)
        raw.append(Vector((-(x_mag + lat_dip + outer_ball), y)))

    # Apply smooth anatomical right-foot warp:
    # - Big toe (+X) extends gently farther forward (-Y); pinky (-X) curves slightly back (+Y)
    # - Subtle medial S-curve in forefoot matching anh2.jpg Top & Bottom views
    warped = []
    for p in raw:
        w_fore = smoothstep(0.02, -0.11, p.y)
        # Skew toe tip subtly toward big toe (+X)
        y_new = p.y - 0.0095 * (p.x / 0.055) * (w_fore ** 1.2)
        # Slight fullness on big-toe corner (+X, front) and gentle taper on pinky (-X, front)
        x_new = p.x + 0.0028 * smoothstep(-0.02, -0.10, p.y)
        if p.x < 0.0:
            x_new += 0.0035 * smoothstep(-0.06, -0.12, p.y) * abs(p.x / 0.055)
        warped.append(Vector((x_new, y_new)))

    # Smooth cyclic Laplacian filter (preserves plump curvature & removes any C1 join inflection)
    pts = warped
    n_p = len(pts)
    for _ in range(18):
        nxt = []
        for i in range(n_p):
            p_m = pts[(i - 1) % n_p]
            p_0 = pts[i]
            p_p = pts[(i + 1) % n_p]
            nxt.append(p_0 * 0.5 + (p_m + p_p) * 0.25)
        pts = nxt

    # Normalize exact bounding box: length = 0.260m, max width = 0.110m, centered at (0, 0)
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    sx = SOLE_MAX_WIDTH / (max(xs) - min(xs))
    sy = SOLE_LENGTH / (max(ys) - min(ys))

    norm_pts = [Vector(((p.x - cx) * sx, (p.y - cy) * sy)) for p in pts]
    return norm_pts


def resample_closed_contour(pts, n_segments: int):
    """
    Resample a closed 2D CCW contour into n_segments evenly spaced points by arc length,
    aligned so index 0 is the exact toe apex (minimum Y) and indices follow CCW order.
    """
    # Rotate list so index 0 is closest to toe apex (min Y)
    toe_idx = min(range(len(pts)), key=lambda i: pts[i].y)
    pts = pts[toe_idx:] + pts[:toe_idx]

    # Cumulative arc lengths around closed loop
    cum = [0.0]
    for i in range(len(pts)):
        nxt = pts[(i + 1) % len(pts)]
        cum.append(cum[-1] + (nxt - pts[i]).length)
    total_len = cum[-1]

    out = []
    j = 0
    for k in range(n_segments):
        target = total_len * (k / n_segments)
        while j < len(pts) - 1 and cum[j + 1] < target:
            j += 1
        seg_len = cum[j + 1] - cum[j]
        t = (target - cum[j]) / seg_len if seg_len > 1e-12 else 0.0
        p0 = pts[j]
        p1 = pts[(j + 1) % len(pts)]
        out.append(p0.lerp(p1, t))

    # Re-verify exact bounding box extents after resampling
    xs = [p.x for p in out]
    ys = [p.y for p in out]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    sx = SOLE_MAX_WIDTH / (max(xs) - min(xs))
    sy = SOLE_LENGTH / (max(ys) - min(ys))
    out = [Vector(((p.x - cx) * sx, (p.y - cy) * sy)) for p in out]
    return out


def inset_contour_2d(pts, dist: float):
    """Inset a CCW 2D contour inward by `dist` along smoothed vertex inward normals."""
    n = len(pts)
    res = []
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        t1 = (p_curr - p_prev).normalized()
        t2 = (p_next - p_curr).normalized()
        # For CCW contour, left-hand normal (-ty, tx) points INWARD
        n1 = Vector((-t1.y, t1.x))
        n2 = Vector((-t2.y, t2.x))
        inward = (n1 + n2)
        if inward.length < 1e-8:
            inward = n1
        else:
            inward.normalize()
        # Miter factor clamped for stability
        denom = max(0.65, inward.dot(n1))
        offset = min(dist / denom, dist * 1.45)
        res.append(p_curr + inward * offset)
    return res


def point_in_polygon_2d(pt: Vector, poly) -> bool:
    """Ray-casting point-in-polygon check."""
    x, y = pt.x, pt.y
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i].x, poly[i].y
        x2, y2 = poly[(i + 1) % n].x, poly[(i + 1) % n].y
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-15) + x1):
            inside = not inside
    return inside


def min_distance_to_polygon_2d(pt: Vector, poly) -> float:
    """Minimum Euclidean distance from 2D point to closed polygon edges."""
    min_d = 1e9
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        ab = b - a
        l2 = ab.length_squared
        if l2 < 1e-12:
            d = (pt - a).length
        else:
            t = max(0.0, min(1.0, (pt - a).dot(ab) / l2))
            proj = a + ab * t
            d = (pt - proj).length
        if d < min_d:
            min_d = d
    return min_d


# ==============================================================================
# COONS-PATCH ALL-QUAD CAP GENERATOR (For 40-segment loop -> 8 x 12 quads)
# ==============================================================================
def build_coons_quad_cap(bm: bmesh.types.BMesh, ring_verts, z_height: float, flip_normal: bool, mat_index: int):
    """
    Fill a 40-vertex CCW boundary loop with an all-quad Coons patch (8 x 12 grid).
    Splits 40-vert loop into:
      Toe edge:    8 segments (indices 36..39, 0..4)
      Medial edge: 12 segments (indices 4..16)
      Heel edge:   8 segments (indices 16..24)
      Lateral:     12 segments (indices 24..36)
    Returns list of created BMFace objects.
    """
    n = len(ring_verts)
    assert n == 40, f"Expected 40 ring vertices, got {n}"
    nx = 8   # columns across width (0..8)
    ny = 12  # rows along length (0..12)

    # Extract 4 boundary chains:
    # Bottom of grid (j=0, toe): i=0..8 goes lateral(-X) -> medial(+X)
    toe_chain = [ring_verts[(36 + i) % 40] for i in range(nx + 1)]
    # Right side of grid (i=nx, medial): j=0..ny goes toe -> heel: indices 4..16
    med_chain = [ring_verts[(4 + j) % 40] for j in range(ny + 1)]
    # Top of grid (j=ny, heel): i=0..nx goes lateral -> medial: indices 24..16
    heel_chain = [ring_verts[(24 - i) % 40] for i in range(nx + 1)]
    # Left side of grid (i=0, lateral): j=0..ny goes toe -> heel: indices 36..24
    lat_chain = [ring_verts[(36 - j) % 40] for j in range(ny + 1)]

    # Corner positions for bilinear Coons interpolation
    p00 = toe_chain[0].co
    p10 = toe_chain[nx].co
    p01 = heel_chain[0].co
    p11 = heel_chain[nx].co

    grid = [[None for _ in range(nx + 1)] for _ in range(ny + 1)]
    for j in range(ny + 1):
        v = j / ny
        for i in range(nx + 1):
            u = i / nx
            if j == 0:
                grid[j][i] = toe_chain[i]
            elif j == ny:
                grid[j][i] = heel_chain[i]
            elif i == 0:
                grid[j][i] = lat_chain[j]
            elif i == nx:
                grid[j][i] = med_chain[j]
            else:
                # Coons patch interior point
                c_u = toe_chain[i].co * (1.0 - v) + heel_chain[i].co * v
                c_v = lat_chain[j].co * (1.0 - u) + med_chain[j].co * u
                c_b = (
                    p00 * (1.0 - u) * (1.0 - v)
                    + p10 * u * (1.0 - v)
                    + p01 * (1.0 - u) * v
                    + p11 * u * v
                )
                pt = c_u + c_v - c_b
                pt.z = z_height
                grid[j][i] = bm.verts.new(pt)

    faces = []
    for j in range(ny):
        for i in range(nx):
            v00 = grid[j][i]
            v10 = grid[j][i + 1]
            v11 = grid[j + 1][i + 1]
            v01 = grid[j + 1][i]
            # Check orientation: u goes -X -> +X, v goes -Y -> +Y
            # (+X) x (+Y) = +Z (upward normal).
            if flip_normal:
                verts = (v00, v01, v11, v10)  # -Z downward normal (bottom sole)
            else:
                verts = (v00, v10, v11, v01)  # +Z upward normal (top footbed)
            f = bm.faces.new(verts)
            f.material_index = mat_index
            faces.append(f)
    return faces


# ==============================================================================
# BUILD FOAM SOLE + DIAGONAL STRIPED FOOTBED (Single Watertight Manifold Block)
# ==============================================================================
def stripe_u(x: float, y: float) -> float:
    """
    Linear coordinate perpendicular to the 26° diagonal stripes.
    Increases from heel (-u) to toe (+u).
    In Top View (-Y up, +X left, -X right), constant u slopes UP-RIGHT at +26°.
    """
    ang = math.radians(STRIPE_ANGLE_DEG)
    return -y * math.cos(ang) + x * math.sin(ang)


def stripe_material_index(x: float, y: float, mat_to_idx: dict) -> int:
    u = stripe_u(x, y)
    for u_max, mat_name in STRIPE_BANDS:
        if u < u_max:
            return mat_to_idx[mat_name]
    return mat_to_idx[STRIPE_BANDS[-1][1]]


def build_sole_mesh(contour_32, mat_to_idx: dict):
    """
    Builds the continuous watertight Foam Sole + 26° bisected Striped Footbed.
    Profile (bottom to top, total Z = 0.025m):
      0: Bottom flat edge        (inset 0.0020m, Z = 0.0000) [Amber]
      1: Bottom micro-bevel mid  (inset 0.0006m, Z = 0.0006) [Amber]  (2-seg 2mm bevel)
      2: Bottom micro-bevel top  (inset 0.0000m, Z = 0.0020) [Amber]
      3: Amber/Golden split      (inset 0.0000m, Z = 0.0060) [Amber below / Golden above]
      4: Golden side upper       (inset 0.0000m, Z = 0.0230) [Golden]
      5: Top outer micro-bevel 1 (inset 0.0006m, Z = 0.0244) [Golden] (2-seg 2mm bevel)
      6: Top outer micro-bevel 2 (inset 0.0020m, Z = 0.0250) [Golden]
      7: Footbed border (inner)  (inset 0.0056m, Z = 0.0250) [Golden rim outside / Stripes inside]
    """
    bm = bmesh.new()

    idx_amber = mat_to_idx["Mat_Amber_BottomSole"]
    idx_golden = mat_to_idx["Mat_Golden_SoleRim"]
    idx_royal = mat_to_idx["Mat_Royal_Stripe"]

    b = BEVEL_SIZE  # 0.002m
    c_mid = b * (1.0 - math.cos(math.radians(45.0)))  # ~0.000586m

    ring_specs = [
        # (inset_dist, z_val, mat_of_band_above_this_ring)
        # Subtle 1.8mm rounded tuck on bottom amber layer creates the clean thin golden rim
        # visible around the amber sole in Bottom View (matching anh2.jpg!) while staying grounded at Z=0.
        (b + 0.0024,           0.0000, idx_amber),            # 0: bottom flat outer edge
        (c_mid + 0.0021,       c_mid,  idx_amber),            # 1: bottom bevel mid (2-seg 2mm)
        (0.0019,               b,      idx_amber),            # 2: bottom bevel top
        (0.0016,               AMBER_HEIGHT, idx_golden),     # 3: amber-to-golden split (0.006m)
        (0.0000,               SOLE_HEIGHT - b, idx_golden),  # 4: golden side wall top (full width)
        (c_mid,                SOLE_HEIGHT - c_mid, idx_golden),  # 5: top outer bevel mid
        (b,                    SOLE_HEIGHT, idx_golden),      # 6: top rim outer edge
        (b + TOP_RIM_WIDTH,    SOLE_HEIGHT, idx_royal),       # 7: footbed inner perimeter
    ]

    rings = []
    for inset_d, z_val, _ in ring_specs:
        pts_2d = contour_32 if inset_d == 0.0 else inset_contour_2d(contour_32, inset_d)
        # Subtle stylized upward rocker at the very front bottom bevel only (keeps flat sole grounded at Z=0!)
        ring_v = []
        for p in pts_2d:
            z = z_val
            ring_v.append(bm.verts.new((p.x, p.y, z)))
        rings.append(ring_v)

    # Connect side & top-rim rings with pure quad strips
    n = len(contour_32)
    for r_i in range(len(rings) - 1):
        r0 = rings[r_i]
        r1 = rings[r_i + 1]
        mat_idx = ring_specs[r_i][2]
        is_smooth = r_i in (0, 1, 2, 3, 4, 5)
        for i in range(n):
            ni = (i + 1) % n
            f = bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
            f.material_index = mat_idx
            f.smooth = is_smooth

    # Build all-quad bottom cap (Amber)
    bottom_faces = build_coons_quad_cap(bm, rings[0], z_height=0.0, flip_normal=True, mat_index=idx_amber)
    for f in bottom_faces:
        f.smooth = False

    # Build all-quad footbed interior cap (temporary material idx_royal, tagged via custom layer)
    footbed_layer = bm.faces.layers.int.new("is_footbed")
    footbed_faces = build_coons_quad_cap(bm, rings[-1], z_height=SOLE_HEIGHT, flip_normal=False, mat_index=idx_royal)
    for f in footbed_faces:
        f.smooth = False
        f[footbed_layer] = 1

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Bisect ONLY the footbed interior faces along the exact 26° diagonal stripe boundaries!
    ang = math.radians(STRIPE_ANGLE_DEG)
    plane_no = Vector((math.sin(ang), -math.cos(ang), 0.0)).normalized()

    cut_values = [b_u for b_u, _ in STRIPE_BANDS[:-1]]
    for u_cut in cut_values:
        # Select current footbed faces + their edges + their verts
        fb_faces = [f for f in bm.faces if f[footbed_layer] == 1]
        fb_edges = list({e for f in fb_faces for e in f.edges})
        fb_verts = list({v for f in fb_faces for v in f.verts})
        geom = fb_faces + fb_edges + fb_verts

        plane_co = plane_no * u_cut
        plane_co.z = SOLE_HEIGHT
        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            dist=0.00015,
            plane_co=plane_co,
            plane_no=plane_no,
            use_snap_center=False,
            clear_outer=False,
            clear_inner=False,
        )

    # Weld any tiny sliver vertices produced near the footbed rim
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0002)

    # Eliminate ALL N-gons (>4 verts) anywhere on the sole (including golden rim faces split by bisect)
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons, quad_method="BEAUTY", ngon_method="BEAUTY")

    # Assign exact diagonal stripe material IDs to all footbed faces based on centroid
    for f in bm.faces:
        if f[footbed_layer] == 1:
            c = f.calc_center_median()
            f.material_index = stripe_material_index(c.x, c.y, mat_to_idx)
            f.smooth = False

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


# ==============================================================================
# SEAMLESS ALL-QUAD Y-STRAP (3-Way Quad Hub Cage + Catmull-Clark Subdiv L1)
# ==============================================================================
def eval_cubic_bezier(p0: Vector, p1: Vector, p2: Vector, p3: Vector, t: float) -> Vector:
    u = 1.0 - t
    return (u ** 3) * p0 + 3.0 * (u ** 2) * t * p1 + 3.0 * u * (t ** 2) * p2 + (t ** 3) * p3


def eval_cubic_bezier_tangent(p0: Vector, p1: Vector, p2: Vector, p3: Vector, t: float) -> Vector:
    u = 1.0 - t
    d = 3.0 * (u ** 2) * (p1 - p0) + 6.0 * u * t * (p2 - p1) + 3.0 * (t ** 2) * (p3 - p2)
    return d.normalized()


def parallel_transport_frame(prev_t: Vector, new_t: Vector, prev_n: Vector, prev_b: Vector):
    """Rotate (prev_n, prev_b) smoothly from prev_t to new_t, strictly preserving handedness."""
    axis = prev_t.cross(new_t)
    sin_a = axis.length
    cos_a = max(-1.0, min(1.0, prev_t.dot(new_t)))
    if sin_a < 1e-7:
        n = (prev_n - new_t * prev_n.dot(new_t)).normalized()
        b = (prev_b - new_t * prev_b.dot(new_t) - n * prev_b.dot(n)).normalized()
        return n, b
    angle = math.atan2(sin_a, cos_a)
    rot = Matrix.Rotation(angle, 3, axis.normalized())
    n_rot = rot @ prev_n
    b_rot = rot @ prev_b
    n = (n_rot - new_t * n_rot.dot(new_t)).normalized()
    b = (b_rot - new_t * b_rot.dot(new_t) - n * b_rot.dot(n)).normalized()
    # Strictly preserve sign of b relative to rotated b_rot (no 180-deg flip!)
    if b.dot(b_rot) < 0.0:
        b = -b
    return n, b


def extrude_quad_branch(bm: bmesh.types.BMesh, start_verts, pts, tangents, n0: Vector, b0: Vector,
                        half_w_fn, half_t_fn, roll_fn, mat_index: int):
    """
    Extrude a 4-vertex quad loop smoothly along sampled curve points `pts[1:]`,
    keeping exact vertex ordering match with `start_verts`:
      start_verts = [(-n,-b), (+n,-b), (+n,+b), (-n,+b)]
    """
    signs = [(-1.0, -1.0), (+1.0, -1.0), (+1.0, +1.0), (-1.0, +1.0)]
    prev_ring = list(start_verts)
    prev_t = tangents[0].normalized()
    # Orthogonalize initial (n0, b0) against prev_t while preserving exact sign
    cur_n = (n0 - prev_t * n0.dot(prev_t)).normalized()
    cur_b = (b0 - prev_t * b0.dot(prev_t) - cur_n * b0.dot(cur_n)).normalized()
    if cur_b.dot(b0) < 0.0:
        cur_b = -cur_b

    num_steps = len(pts) - 1
    for step in range(1, len(pts)):
        u = step / num_steps
        t_vec = tangents[step].normalized()
        cur_n, cur_b = parallel_transport_frame(prev_t, t_vec, cur_n, cur_b)
        prev_t = t_vec

        # Optional gentle aesthetic roll so strap hugs the foot naturally
        roll = roll_fn(u)
        if abs(roll) > 1e-6:
            rmat = Matrix.Rotation(roll, 3, t_vec)
            use_n = (rmat @ cur_n).normalized()
            use_b = (rmat @ cur_b).normalized()
        else:
            use_n = cur_n
            use_b = cur_b

        hw = half_w_fn(u)
        ht = half_t_fn(u)
        center = pts[step]

        new_ring = []
        for (st, sw) in signs:
            pos = center + use_n * (st * ht) + use_b * (sw * hw)
            new_ring.append(bm.verts.new(pos))

        for k in range(4):
            nk = (k + 1) % 4
            f = bm.faces.new((prev_ring[k], prev_ring[nk], new_ring[nk], new_ring[k]))
            f.material_index = mat_index
            f.smooth = True

        prev_ring = new_ring

    # Watertight end cap (inside sole at Z <= 0.020m)
    cap = bm.faces.new(tuple(prev_ring))
    cap.material_index = mat_index
    cap.smooth = True


def build_ystrap_object(mat_cream: bpy.types.Material, contour_32) -> bpy.types.Object:
    """
    Builds a 100% manifold, all-quad, seamless Y-strap using a 3-way quad cage
    subdivided by Catmull-Clark Level 1 (applied):
      - 8-sided smooth rounded oval/capsule cross-section (~0.014m wide x ~0.006m thick)
      - 18 quad segments along each curved arm
      - Smooth organic Y-fork saddle (zero hard seams or overlapping tubes)
      - All 3 anchors embedded >= 5mm below footbed (Z_b <= 0.0195m), strictly inside sole contour.
    """
    bm = bmesh.new()

    # Hub center (Fork Junction): slightly medial (+X) & tilted gently back
    # Matches anh1.jpg / anh2.jpg: sleek fork at Z ~ 0.052m, arches peaking smoothly ~0.071m
    p_fork = Vector((0.006, -0.070, 0.0515))
    # Local hub basis tilted backward ~15 deg around X so toe post leans smoothly
    tilt = math.radians(-15.0)
    hx = Vector((1.0, 0.0, 0.0))
    hy = Vector((0.0, math.cos(tilt), math.sin(tilt)))   # back (+Y_b)
    hz = Vector((0.0, -math.sin(tilt), math.cos(tilt)))  # up (+Z_b)

    # Hub cage half-extents (accounting for Catmull-Clark L1 ~0.82 shrinkage)
    hub_hx = 0.0070   # X width of hub
    hub_hy = 0.0038   # Y thickness (front-to-back) -> ~0.0062m post-subdiv
    hub_hz = 0.0074   # Z height of fork junction -> ~0.0125m strap width post-subdiv

    # Create 8 corner vertices of hub cube: corners[(sx, sy, sz)]
    corners = {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                # Slight flare at top corners for organic Y-fork contour
                flare = 1.08 if sz == 1 else 0.94
                pos = (
                    p_fork
                    + hx * (sx * hub_hx * flare)
                    + hy * (sy * hub_hy)
                    + hz * (sz * hub_hz)
                )
                corners[(sx, sy, sz)] = bm.verts.new(pos)

    # Keep 3 non-extruded hub faces: Top (saddle), Front (-Y), Back (+Y)
    # Saddle top face dipped slightly downward in center via subtle z offset on top? (quad stays clean)
    hub_top = bm.faces.new((
        corners[(-1, -1, 1)],
        corners[(1, -1, 1)],
        corners[(1, 1, 1)],
        corners[(-1, 1, 1)],
    ))
    hub_front = bm.faces.new((
        corners[(-1, -1, -1)],
        corners[(1, -1, -1)],
        corners[(1, -1, 1)],
        corners[(-1, -1, 1)],
    ))
    hub_back = bm.faces.new((
        corners[(1, 1, -1)],
        corners[(-1, 1, -1)],
        corners[(-1, 1, 1)],
        corners[(1, 1, 1)],
    ))
    for f in (hub_top, hub_front, hub_back):
        f.material_index = 0
        f.smooth = True

    # --------------------------------------------------------------------------
    # BRANCH 1: TOE POST (down from sz = -1 face to Z = 0.0185m, embedded 6.5mm)
    # --------------------------------------------------------------------------
    # Start ring on sz = -1: signs = [(-1,-1), (+1,-1), (+1,+1), (-1,+1)] in (n, b) = (hx, hy)
    post_start = [
        corners[(-1, -1, -1)],
        corners[(1, -1, -1)],
        corners[(1, 1, -1)],
        corners[(-1, 1, -1)],
    ]
    p_post0 = p_fork - hz * hub_hz
    p_post1 = Vector((0.0070, -0.076, 0.039))
    p_post2 = Vector((0.0080, -0.081, 0.029))
    p_post3 = Vector((0.0080, -0.082, 0.0185))  # 6.5mm below 0.025m footbed!

    n_post_segs = 5
    post_pts = [eval_cubic_bezier(p_post0, p_post1, p_post2, p_post3, i / n_post_segs) for i in range(n_post_segs + 1)]
    post_tans = [eval_cubic_bezier_tangent(p_post0, p_post1, p_post2, p_post3, i / n_post_segs) for i in range(n_post_segs + 1)]

    # Smooth transition from hub bottom to rounded vertical toe post (~9-10mm post-subdiv)
    extrude_quad_branch(
        bm,
        start_verts=post_start,
        pts=post_pts,
        tangents=post_tans,
        n0=hx,
        b0=hy,
        half_w_fn=lambda u: 0.0042 + 0.0012 * u,   # ~0.0088m post-subdiv front-back
        half_t_fn=lambda u: 0.0060 - 0.0004 * u,   # ~0.0094m post-subdiv left-right
        roll_fn=lambda u: 0.0,
        mat_index=0,
    )

    # Query exact medial (+X) and lateral (-X) sole outer contour X at anchor Y = +0.022m
    def contour_x_at_y(target_y: float):
        xs_pos, xs_neg = [], []
        n_c = len(contour_32)
        for i in range(n_c):
            a = contour_32[i]
            b = contour_32[(i + 1) % n_c]
            if (a.y <= target_y <= b.y) or (b.y <= target_y <= a.y):
                dy = b.y - a.y
                t = 0.0 if abs(dy) < 1e-9 else (target_y - a.y) / dy
                x_hit = a.x + t * (b.x - a.x)
                if x_hit >= 0.0:
                    xs_pos.append(x_hit)
                else:
                    xs_neg.append(x_hit)
        return (max(xs_pos) if xs_pos else 0.042), (min(xs_neg) if xs_neg else -0.045)

    anchor_y = 0.022
    rim_x_med, rim_x_lat = contour_x_at_y(anchor_y)
    # Place anchor centers cleanly inside footbed (~9.5mm inside outer contour, well inside golden rim)
    med_anchor_x = rim_x_med - 0.0100
    lat_anchor_x = rim_x_lat + 0.0100

    # --------------------------------------------------------------------------
    # BRANCH 2: MEDIAL ARM (+X, big-toe side)
    # Wide, graceful double-arch silhouette (matches anh1.jpg & anh2.jpg Front/Back/Top/3-4)
    # --------------------------------------------------------------------------
    med_start = [
        corners[(1, -1, -1)],
        corners[(1, 1, -1)],
        corners[(1, 1, 1)],
        corners[(1, -1, 1)],
    ]
    p_med0 = p_fork + hx * hub_hx
    p_med1 = Vector((rim_x_med * 0.96, -0.050, 0.075))   # Relaxed wide-shouldered arch
    p_med2 = Vector((rim_x_med + 0.004,  0.002, 0.062))  # Sweeps wide over outer footbed edge
    p_med3 = Vector((med_anchor_x, anchor_y, 0.0185))    # Plugged cleanly inside medial footbed (Z=18.5mm)

    n_arm_segs = 9  # -> 18 smooth quad segments after Subdiv L1
    med_pts = [eval_cubic_bezier(p_med0, p_med1, p_med2, p_med3, i / n_arm_segs) for i in range(n_arm_segs + 1)]
    med_tans = [eval_cubic_bezier_tangent(p_med0, p_med1, p_med2, p_med3, i / n_arm_segs) for i in range(n_arm_segs + 1)]

    extrude_quad_branch(
        bm,
        start_verts=med_start,
        pts=med_pts,
        tangents=med_tans,
        n0=hy,
        b0=hz,
        half_w_fn=lambda u: 0.0086 * (1.0 - 0.24 * (u ** 1.5)),  # ~0.014m arch -> ~0.0105m at socket
        half_t_fn=lambda u: 0.0036 * (1.0 - 0.10 * u),           # ~0.006m thick post-subdiv
        roll_fn=lambda u: math.radians(-16.0) * math.sin(math.pi * min(1.0, u * 1.1)),
        mat_index=0,
    )

    # --------------------------------------------------------------------------
    # BRANCH 3: LATERAL ARM (-X, pinky-toe side)
    # --------------------------------------------------------------------------
    lat_start = [
        corners[(-1, -1, -1)],
        corners[(-1, 1, -1)],
        corners[(-1, 1, 1)],
        corners[(-1, -1, 1)],
    ]
    p_lat0 = p_fork - hx * hub_hx
    p_lat1 = Vector((rim_x_lat * 0.86, -0.050, 0.075))   # Balanced wide-shouldered arch
    p_lat2 = Vector((rim_x_lat - 0.004,  0.002, 0.062))  # Sweeps wide over lateral footbed edge
    p_lat3 = Vector((lat_anchor_x, anchor_y, 0.0185))    # Plugged cleanly inside lateral footbed (Z=18.5mm)

    lat_pts = [eval_cubic_bezier(p_lat0, p_lat1, p_lat2, p_lat3, i / n_arm_segs) for i in range(n_arm_segs + 1)]
    lat_tans = [eval_cubic_bezier_tangent(p_lat0, p_lat1, p_lat2, p_lat3, i / n_arm_segs) for i in range(n_arm_segs + 1)]

    extrude_quad_branch(
        bm,
        start_verts=lat_start,
        pts=lat_pts,
        tangents=lat_tans,
        n0=hy,
        b0=hz,
        half_w_fn=lambda u: 0.0086 * (1.0 - 0.24 * (u ** 1.5)),
        half_t_fn=lambda u: 0.0036 * (1.0 - 0.10 * u),
        roll_fn=lambda u: math.radians(16.0) * math.sin(math.pi * min(1.0, u * 1.1)),
        mat_index=0,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Convert to Blender Object & apply Catmull-Clark Subdivision Level 1
    mesh = bpy.data.meshes.new("Mesh_YStrap_Temp")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Obj_YStrap_Temp", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat_cream)

    mod = obj.modifiers.new("Subsurf_YStrap", type="SUBSURF")
    mod.levels = 1
    mod.render_levels = 1
    mod.subdivision_type = "CATMULL_CLARK"

    # Apply Subsurf via depsgraph
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    eval_mesh = bpy.data.meshes.new_from_object(eval_obj)
    obj.modifiers.clear()
    old_mesh = obj.data
    obj.data = eval_mesh
    bpy.data.meshes.remove(old_mesh)

    # Verify & fine-tune peak height to ~0.072m and ensure smooth shading
    bm2 = bmesh.new()
    bm2.from_mesh(obj.data)
    max_z = max(v.co.z for v in bm2.verts)
    target_max_z = 0.072
    # Scale strap vertices above footbed gently around Z = 0.025m if peak deviates > 1mm
    if abs(max_z - target_max_z) > 0.001:
        scale_z = (target_max_z - SOLE_HEIGHT) / (max_z - SOLE_HEIGHT)
        for v in bm2.verts:
            if v.co.z > SOLE_HEIGHT:
                v.co.z = SOLE_HEIGHT + (v.co.z - SOLE_HEIGHT) * scale_z
    for f in bm2.faces:
        f.smooth = True
    bmesh.ops.recalc_face_normals(bm2, faces=bm2.faces)
    bm2.to_mesh(obj.data)
    bm2.free()
    obj.data.update()

    return obj


# ==============================================================================
# BUILD COMPLETE RIGHT SHOE, CLEAN UVs, COLLIDER & MIRRORED LEFT SHOE
# ==============================================================================
def build_clean_uvs(obj: bpy.types.Object):
    """
    Generate a clean non-overlapping UV map with 3 clear islands:
      1) Footbed top (planar projection)
      2) Sole rim & bottom
      3) Y-Strap
    with generous padding (>= 16 px at 2048x2048 -> margin >= 0.01).
    """
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)

    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.015, area_weight=0.0)
    bpy.ops.object.mode_set(mode="OBJECT")


def build_collider_mesh(name: str, contour_pts) -> bpy.types.Object:
    """
    Build a simple 8-sided convex hull prism hugging the sole (10-12 faces, no strap).
    Hidden from render & viewport by default (UCX convention).
    """
    bm = bmesh.new()
    # Sample 8 evenly spaced points from the sole contour
    step = len(contour_pts) // 8
    pts8 = [contour_pts[i * step] for i in range(8)]
    bot_v = [bm.verts.new((p.x, p.y, 0.0)) for p in pts8]
    top_v = [bm.verts.new((p.x, p.y, SOLE_HEIGHT)) for p in pts8]

    for i in range(8):
        ni = (i + 1) % 8
        bm.faces.new((bot_v[i], bot_v[ni], top_v[ni], top_v[i]))
    # Triangulated/quad top & bottom caps (0 N-gons even on collider)
    bm.faces.new(tuple(reversed(bot_v)))
    bm.faces.new(tuple(top_v))
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    bmesh.ops.triangulate(bm, faces=ngons)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    col_obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(col_obj)
    col_obj.display_type = "WIRE"
    col_obj.hide_render = True
    col_obj.hide_viewport = True
    return col_obj


def build_right_flip_flop(mats: dict):
    contour_raw = evaluate_raw_foot_outline(512)
    contour_32 = resample_closed_contour(contour_raw, PERIMETER_SEGMENTS)

    mat_list = list(PALETTE_HEX.keys())
    mat_to_idx = {name: i for i, name in enumerate(mat_list)}

    # 1. Build Sole object
    bm_sole = build_sole_mesh(contour_32, mat_to_idx)
    sole_mesh = bpy.data.meshes.new("SM_FlipFlop_Right_Mesh")
    bm_sole.to_mesh(sole_mesh)
    bm_sole.free()
    sole_obj = bpy.data.objects.new("SM_FlipFlop_Right", sole_mesh)
    bpy.context.collection.objects.link(sole_obj)
    for m_name in mat_list:
        sole_obj.data.materials.append(mats[m_name])

    # 2. Build Y-Strap object
    strap_obj = build_ystrap_object(mats["Mat_Cream_YStrap"], contour_32)

    # Pre-join QA check on strap embedding & contour clearance
    verify_strap_embedding(strap_obj, contour_32)

    # 3. Join Strap into Sole -> SM_FlipFlop_Right
    bpy.ops.object.select_all(action="DESELECT")
    sole_obj.select_set(True)
    strap_obj.select_set(True)
    bpy.context.view_layer.objects.active = sole_obj
    bpy.ops.object.join()

    # 4. Merge by Distance (0.0001m) & Recalculate Normals Outside
    bm = bmesh.new()
    bm.from_mesh(sole_obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Ensure exact floor contact min_z == 0.0000 and XY centered at geometric bottom center
    min_z = min(v.co.z for v in bm.verts)
    if abs(min_z) > 1e-7:
        for v in bm.verts:
            v.co.z -= min_z
    bm.to_mesh(sole_obj.data)
    bm.free()
    sole_obj.data.update()

    # 5. Apply All Transforms & create clean UVs
    bpy.ops.object.select_all(action="DESELECT")
    sole_obj.select_set(True)
    bpy.context.view_layer.objects.active = sole_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    build_clean_uvs(sole_obj)

    # 6. Build collider UCX_FlipFlop_Right
    ucx_right = build_collider_mesh("UCX_FlipFlop_Right", contour_32)
    ucx_right.parent = sole_obj

    return sole_obj, ucx_right, contour_32


def mirror_left_flip_flop(right_obj: bpy.types.Object, ucx_right: bpy.types.Object):
    """
    Create SM_FlipFlop_Left by mirroring across X, applying Scale, and
    explicitly recalculating face normals outside (prevents inverted backface culling).
    """
    left_mesh = right_obj.data.copy()
    left_mesh.name = "SM_FlipFlop_Left_Mesh"
    left_obj = bpy.data.objects.new("SM_FlipFlop_Left", left_mesh)
    bpy.context.collection.objects.link(left_obj)

    left_obj.scale = (-1.0, 1.0, 1.0)
    bpy.ops.object.select_all(action="DESELECT")
    left_obj.select_set(True)
    bpy.context.view_layer.objects.active = left_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Mandatory post-mirror normal fix + merge by distance
    bm = bmesh.new()
    bm.from_mesh(left_obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(left_obj.data)
    bm.free()
    left_obj.data.update()

    # Mirror collider too
    ucx_left_mesh = ucx_right.data.copy()
    ucx_left_mesh.name = "UCX_FlipFlop_Left_Mesh"
    ucx_left = bpy.data.objects.new("UCX_FlipFlop_Left", ucx_left_mesh)
    bpy.context.collection.objects.link(ucx_left)
    ucx_left.scale = (-1.0, 1.0, 1.0)
    ucx_left.display_type = "WIRE"
    ucx_left.hide_render = True
    ucx_left.hide_viewport = False  # Temporarily unhide to apply scale cleanly
    bpy.ops.object.select_all(action="DESELECT")
    ucx_left.select_set(True)
    bpy.context.view_layer.objects.active = ucx_left
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bm_c = bmesh.new()
    bm_c.from_mesh(ucx_left.data)
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    bm_c.to_mesh(ucx_left.data)
    bm_c.free()
    ucx_left.hide_viewport = True
    ucx_left.parent = left_obj

    return left_obj, ucx_left


# ==============================================================================
# AUTOMATED QA SUITE
# ==============================================================================
def verify_strap_embedding(strap_obj: bpy.types.Object, contour_32):
    """
    Verify all 3 strap anchors penetrate >= 5mm below footbed (Z <= 0.020m)
    and zero submerged strap vertices poke outside the sole outer rim.
    """
    bm = bmesh.new()
    bm.from_mesh(strap_obj.data)
    verts = list(bm.verts)

    # Partition vertices below Z = 0.024m into 3 anchor clusters (toe, medial, lateral)
    submerged = [v.co for v in verts if v.co.z <= SOLE_HEIGHT - 0.0005]
    toe_sub = [p for p in submerged if p.y < -0.04]
    med_sub = [p for p in submerged if p.y >= -0.04 and p.x > 0.0]
    lat_sub = [p for p in submerged if p.y >= -0.04 and p.x <= 0.0]

    assert toe_sub, "QA FAIL: Toe post does not penetrate footbed!"
    assert med_sub, "QA FAIL: Medial strap arm does not penetrate footbed!"
    assert lat_sub, "QA FAIL: Lateral strap arm does not penetrate footbed!"

    toe_min_z = min(p.z for p in toe_sub)
    med_min_z = min(p.z for p in med_sub)
    lat_min_z = min(p.z for p in lat_sub)

    assert toe_min_z <= SOLE_HEIGHT - 0.005, f"QA FAIL: Toe post embed < 5mm (min_z={toe_min_z:.4f})"
    assert med_min_z <= SOLE_HEIGHT - 0.005, f"QA FAIL: Medial anchor embed < 5mm (min_z={med_min_z:.4f})"
    assert lat_min_z <= SOLE_HEIGHT - 0.005, f"QA FAIL: Lateral anchor embed < 5mm (min_z={lat_min_z:.4f})"

    # Ensure no submerged vertex pokes outside outer sole contour (strictly inside with >= 1.5mm margin)
    outer_check_poly = inset_contour_2d(contour_32, 0.0012)
    poking = [p for p in submerged if not point_in_polygon_2d(Vector((p.x, p.y)), outer_check_poly)]
    assert len(poking) == 0, f"QA FAIL: {len(poking)} submerged strap vertices poke outside golden sole rim!"

    print(
        f"[QA PASS] Strap embedding: toe={SOLE_HEIGHT - toe_min_z:.4f}m, "
        f"medial={SOLE_HEIGHT - med_min_z:.4f}m, lateral={SOLE_HEIGHT - lat_min_z:.4f}m "
        f"(all >= 0.005m, 0 rim clipping)"
    )
    bm.free()


def connected_components_signed_volumes(bm: bmesh.types.BMesh):
    """Compute signed volume of each connected shell to guarantee 0 inverted islands."""
    visited = set()
    volumes = []
    for f in bm.faces:
        if f in visited:
            continue
        stack = [f]
        comp = []
        visited.add(f)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.edges:
                for lf in e.link_faces:
                    if lf not in visited:
                        visited.add(lf)
                        stack.append(lf)
        # Signed volume of closed shell = sum(v0 . (v1 x v2)) / 6 over triangulated faces
        vol = 0.0
        for cf in comp:
            vs = [v.co for v in cf.verts]
            v0 = vs[0]
            for k in range(1, len(vs) - 1):
                vol += v0.dot(vs[k].cross(vs[k + 1])) / 6.0
        volumes.append((len(comp), vol))
    return volumes


def run_mesh_qa(obj: bpy.types.Object) -> dict:
    """Run comprehensive mesh, topology, normal, dimension, and polycount QA."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    boundary = sum(1 for e in bm.edges if e.is_boundary)
    ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    tris_faces = sum(1 for f in bm.faces if len(f.verts) == 3)
    loose_verts = sum(1 for v in bm.verts if len(v.link_edges) == 0)
    degen_faces = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
    total_tris = sum(len(f.verts) - 2 for f in bm.faces)

    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    dim_x = max(xs) - min(xs)
    dim_y = max(ys) - min(ys)
    dim_z = max(zs) - min(zs)
    min_z = min(zs)

    shell_vols = connected_components_signed_volumes(bm)
    inverted_shells = [sv for sv in shell_vols if sv[1] <= 0.0]

    # Check bottom face normals point -Z and footbed normals point +Z
    bad_bottom = sum(
        1 for f in bm.faces
        if f.calc_center_median().z < 0.0002 and f.normal.z > -0.9
    )
    bad_top = sum(
        1 for f in bm.faces
        if abs(f.calc_center_median().z - SOLE_HEIGHT) < 0.0002
        and f.material_index in (0, 1, 2)
        and f.normal.z < 0.9
    )

    bm.free()

    report = {
        "object": obj.name,
        "verts": len(obj.data.vertices),
        "faces": len(obj.data.polygons),
        "quads": quads,
        "tri_faces": tris_faces,
        "ngons": ngons,
        "total_tris": total_tris,
        "non_manifold_edges": non_manifold,
        "boundary_edges": boundary,
        "loose_verts": loose_verts,
        "degenerate_faces": degen_faces,
        "shells_signed_volumes": shell_vols,
        "inverted_shells": len(inverted_shells),
        "bad_bottom_normals": bad_bottom,
        "bad_top_normals": bad_top,
        "bbox_m": (round(dim_x, 4), round(dim_y, 4), round(dim_z, 4)),
        "min_z_m": round(min_z, 6),
    }

    print(f"[QA REPORT] {obj.name}: {json.dumps(report)}")

    assert non_manifold == 0, f"{obj.name}: non-manifold edges = {non_manifold}"
    assert boundary == 0, f"{obj.name}: open boundary edges = {boundary}"
    assert ngons == 0, f"{obj.name}: N-gons found = {ngons}"
    assert loose_verts == 0, f"{obj.name}: loose verts = {loose_verts}"
    assert degen_faces == 0, f"{obj.name}: degenerate faces = {degen_faces}"
    assert len(inverted_shells) == 0, f"{obj.name}: inverted normal shells = {inverted_shells}"
    assert bad_bottom == 0, f"{obj.name}: inverted bottom faces = {bad_bottom}"
    assert bad_top == 0, f"{obj.name}: inverted footbed faces = {bad_top}"
    assert 1200 <= total_tris <= 2200, f"{obj.name}: polycount {total_tris} outside 1200-2200 budget"
    assert abs(min_z) < 1e-4, f"{obj.name}: min_z={min_z} not grounded at 0.0"
    assert abs(dim_y - SOLE_LENGTH) < 0.002, f"{obj.name}: length {dim_y:.4f} != {SOLE_LENGTH}"
    assert abs(dim_x - SOLE_MAX_WIDTH) < 0.002, f"{obj.name}: width {dim_x:.4f} != {SOLE_MAX_WIDTH}"
    assert abs(dim_z - 0.072) < 0.004, f"{obj.name}: total height {dim_z:.4f} != ~0.072"

    return report


# ==============================================================================
# RENDERING PREVIEWS (Pure #FFFFFF background, 6-view 2x3 + 1024x1024 3/4)
# ==============================================================================
def point_camera_at(cam_obj: bpy.types.Object, location: Vector, target: Vector, up_vec: Vector):
    """Exact orthonormal camera look-at transform."""
    forward = (target - location).normalized()
    right = forward.cross(up_vec).normalized()
    true_up = right.cross(forward).normalized()
    # Blender camera looks along -Z, with +X right and +Y up
    rot_mat = Matrix((
        (right.x, true_up.x, -forward.x),
        (right.y, true_up.y, -forward.y),
        (right.z, true_up.z, -forward.z),
    ))
    cam_obj.location = location
    cam_obj.rotation_euler = rot_mat.to_euler()


def render_image_to_numpy(scene, cam_obj, width: int, height: int, tmp_path: str) -> np.ndarray:
    scene.camera = cam_obj
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.filepath = tmp_path
    bpy.ops.render.render(write_still=True)

    img = bpy.data.images.load(tmp_path)
    arr = np.array(img.pixels[:], dtype=np.float32).reshape((height, width, 4))
    bpy.data.images.remove(img)
    return arr


def save_numpy_rgba_as_png(arr: np.ndarray, out_path: str):
    h, w, _ = arr.shape
    img = bpy.data.images.new("Grid_Export_Temp", width=w, height=h, alpha=False)
    img.colorspace_settings.name = "sRGB"
    img.pixels.foreach_set(arr.ravel())
    img.filepath_raw = out_path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def render_previews(right_obj: bpy.types.Object):
    """
    Renders:
      1) preview_3_4.png (1024x1024) matching anh1.jpg
      2) preview_turnaround.png (1920x1280, 2x3 grid) matching anh2.jpg:
           Row 1: Front | Side | 3/4
           Row 2: Back  | Bottom | Top
    """
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("Preview_Cam")
    cam_obj = bpy.data.objects.new("Preview_Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)

    center = Vector((0.0, 0.0, 0.032))
    center_flat = Vector((0.0, 0.0, 0.014))

    # --- 1. Render preview_3_4.png (1024x1024, matches anh1.jpg angle) ---
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 0.275
    cam_data.clip_start = 0.01
    cam_data.clip_end = 10.0
    # Camera in (+X, -Y, +Z): Toe bottom-left, Heel top-right, medial (+X) rim on lower-right
    point_camera_at(
        cam_obj,
        location=Vector((0.38, -0.34, 0.44)),
        target=Vector((0.0, -0.002, 0.020)),
        up_vec=Vector((0.0, 0.0, 1.0)),
    )
    scene.camera = cam_obj
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100
    scene.render.filepath = PREVIEW_3_4_PATH
    bpy.ops.render.render(write_still=True)
    print(f"[RENDER] Saved {PREVIEW_3_4_PATH}")

    # --- 2. Render 6 views for preview_turnaround.png (2x3 grid, each tile 640x640 -> 1920x1280) ---
    tile = 640
    tmp_tile_path = os.path.join(OUTPUT_DIR, "_tmp_tile_render.png")

    # View definitions matching anh2.jpg:
    # (name, location, target, up_vec, ortho_scale)
    views = [
        # Row 1 (top): Front, Side, 3/4
        ("Front",  Vector((0.0, -0.60, 0.115)), Vector((0.0, 0.0, 0.025)), Vector((0.0, 0.0, 1.0)), 0.190),
        ("Side",   Vector((0.60, 0.0,  0.085)), Vector((0.0, 0.0, 0.025)), Vector((0.0, 0.0, 1.0)), 0.305),
        ("3_4",    Vector((0.38, -0.34, 0.44)), Vector((0.0, -0.002, 0.020)), Vector((0.0, 0.0, 1.0)), 0.275),
        # Row 2 (bottom): Back, Bottom, Top
        ("Back",   Vector((0.0,  0.60, 0.115)), Vector((0.0, 0.0, 0.025)), Vector((0.0, 0.0, 1.0)), 0.190),
        ("Bottom", Vector((0.0,  0.0, -0.60)),  center_flat,               Vector((0.0, -1.0, 0.0)), 0.305),
        ("Top",    Vector((0.0,  0.0,  0.60)),  center_flat,               Vector((0.0, -1.0, 0.0)), 0.305),
    ]

    tiles = []
    for v_name, loc, tgt, up, o_scale in views:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = o_scale
        point_camera_at(cam_obj, loc, tgt, up)
        arr = render_image_to_numpy(scene, cam_obj, tile, tile, tmp_tile_path)
        tiles.append(arr)

    if os.path.exists(tmp_tile_path):
        os.remove(tmp_tile_path)

    # Note: Blender image pixel buffer is bottom-to-top (row 0 = bottom of image).
    # So Row 2 (Back, Bottom, Top) sits in y=[0:tile], Row 1 (Front, Side, 3/4) sits in y=[tile:2*tile].
    grid = np.ones((tile * 2, tile * 3, 4), dtype=np.float32)
    # Top row in final image = tiles[0], tiles[1], tiles[2]
    grid[tile:2 * tile, 0:tile, :] = tiles[0]
    grid[tile:2 * tile, tile:2 * tile, :] = tiles[1]
    grid[tile:2 * tile, 2 * tile:3 * tile, :] = tiles[2]
    # Bottom row in final image = tiles[3], tiles[4], tiles[5]
    grid[0:tile, 0:tile, :] = tiles[3]
    grid[0:tile, tile:2 * tile, :] = tiles[4]
    grid[0:tile, 2 * tile:3 * tile, :] = tiles[5]

    save_numpy_rgba_as_png(grid, PREVIEW_TURNAROUND_PATH)
    print(f"[RENDER] Saved {PREVIEW_TURNAROUND_PATH}")

    # Clean up temporary camera
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data, do_unlink=True)


def render_pair_qa_if_requested(root_obj: bpy.types.Object):
    """Optional pair visual QA render to a scratch path outside workspace."""
    if not PAIR_QA_PATH:
        return
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("Pair_QA_Cam")
    cam_obj = bpy.data.objects.new("Pair_QA_Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)

    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 0.38
    point_camera_at(
        cam_obj,
        location=Vector((0.25, -0.52, 0.44)),
        target=Vector((0.0, 0.0, 0.025)),
        up_vec=Vector((0.0, 0.0, 1.0)),
    )
    scene.camera = cam_obj
    scene.render.resolution_x = 960
    scene.render.resolution_y = 720
    scene.render.filepath = PAIR_QA_PATH
    bpy.ops.render.render(write_still=True)
    print(f"[RENDER] Saved Pair QA preview to {PAIR_QA_PATH}")

    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data, do_unlink=True)


# ==============================================================================
# PAIR ASSEMBLY, CLEANUP, SAVE .BLEND, EXPORT .GLB & VERIFY GLB
# ==============================================================================
def assemble_pair_hierarchy(right_obj, left_obj):
    """
    Assemble Root_FlipFlop_Pair at (0,0,0) with anatomical +Z-Forward pair layout:
      - SM_FlipFlop_Right at anatomical right: Blender (-0.075, +0.015, 0.0), Rot Z = -14°
        -> glTF (+Y Up): (-0.075, 0.0, -0.015), Rot Y = -14° (big toe facing inward toward X=0)
      - SM_FlipFlop_Left at anatomical left: Blender (+0.075, -0.015, 0.0), Rot Z = +14°
        -> glTF (+Y Up): (+0.075, 0.0, +0.015), Rot Y = +14° (big toe facing inward toward X=0)
    Both shoes keep their own local Origin at sole bottom center (0,0,0) and Scale (1,1,1).
    """
    root = bpy.data.objects.new("Root_FlipFlop_Pair", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.05
    bpy.context.collection.objects.link(root)

    right_obj.parent = root
    left_obj.parent = root

    right_obj.location = Vector((-0.075, 0.015, 0.0))
    right_obj.rotation_euler = Euler((0.0, 0.0, math.radians(-14.0)), "XYZ")

    left_obj.location = Vector((0.075, -0.015, 0.0))
    left_obj.rotation_euler = Euler((0.0, 0.0, math.radians(14.0)), "XYZ")

    bpy.context.view_layer.update()

    # Check true 3D minimum distance between Right & Left world-space vertices (no overlap)
    r_mat = right_obj.matrix_world
    l_mat = left_obj.matrix_world
    r_pts = np.array([(r_mat @ v.co)[:] for v in right_obj.data.vertices], dtype=np.float64)
    l_pts = np.array([(l_mat @ v.co)[:] for v in left_obj.data.vertices], dtype=np.float64)
    # Pairwise 3D Euclidean distance matrix via numpy broadcasting
    diff = r_pts[:, None, :] - l_pts[None, :, :]
    min_dist = float(np.sqrt(np.min(np.sum(diff * diff, axis=2))))
    # Also check strict X separation along matching Y slices (right shoe strictly to -X of left shoe)
    max_rx = float(np.max(r_pts[:, 0]))
    min_lx = float(np.min(l_pts[:, 0]))
    assert min_dist > 0.008 and max_rx < min_lx, (
        f"QA FAIL: Pair shoes overlap or too close! min_3d_dist={min_dist:.4f}m, "
        f"max_right_x={max_rx:.4f}m, min_left_x={min_lx:.4f}m"
    )
    print(
        f"[QA PASS] Pair spacing clean: true 3D clearance={min_dist:.4f}m, "
        f"X gap={min_lx - max_rx:.4f}m (zero intersection)"
    )
    return root


def clean_scene_for_export():
    """Remove any leftover cameras, lights, or orphan datablocks before saving/exporting."""
    for obj in list(bpy.data.objects):
        if obj.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)


def verify_exported_glb(glb_path: str):
    """Parse exported GLB binary JSON chunk to verify KHR_materials_unlit, exact HEX colors, +Y Up."""
    with open(glb_path, "rb") as f:
        magic, version, length = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF" and version == 2, "Invalid GLB header"
        chunk_len, chunk_type = struct.unpack("<I4s", f.read(8))
        assert chunk_type == b"JSON", "First GLB chunk is not JSON"
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))

    assert "cameras" not in gltf or len(gltf["cameras"]) == 0, "GLB contains unexpected cameras"
    assert "extensionsUsed" in gltf and "KHR_materials_unlit" in gltf["extensionsUsed"], \
        "GLB missing KHR_materials_unlit extension!"

    # Verify all 6 materials & exact sRGB HEX round-trip
    mats = {m["name"]: m for m in gltf.get("materials", [])}
    for name, expected_hex in PALETTE_HEX.items():
        assert name in mats, f"GLB missing material {name}"
        m = mats[name]
        assert "KHR_materials_unlit" in m.get("extensions", {}), f"{name} is not KHR_materials_unlit"
        bcf = m["pbrMetallicRoughness"]["baseColorFactor"]
        # Convert linear -> sRGB 0..255
        def lin2srgb8(c):
            s = 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055
            return int(round(max(0.0, min(1.0, s)) * 255.0))
        got_hex = "#{:02X}{:02X}{:02X}".format(lin2srgb8(bcf[0]), lin2srgb8(bcf[1]), lin2srgb8(bcf[2]))
        assert got_hex == expected_hex.upper(), f"HEX mismatch on {name}: got {got_hex}, expected {expected_hex}"

    # Verify hierarchy nodes
    node_names = [n["name"] for n in gltf.get("nodes", [])]
    for req in ("Root_FlipFlop_Pair", "SM_FlipFlop_Right", "SM_FlipFlop_Left"):
        assert req in node_names, f"GLB missing required node {req}"

    size_kb = os.path.getsize(glb_path) / 1024.0
    print(f"[QA PASS] GLB verified: {size_kb:.1f} KB | KHR_materials_unlit=True | 6/6 exact HEX | nodes={node_names}")


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    print("=" * 68)
    print("BUILDING STYLIZED FLIP-FLOP 3D MODEL (BLENDER 5.3 PIPELINE)")
    print("=" * 68)

    reset_scene()
    mats = create_all_materials()

    # 1. Build canonical Right Flip-Flop at origin (0,0,0)
    right_obj, ucx_right, contour_32 = build_right_flip_flop(mats)
    run_mesh_qa(right_obj)

    # 2. Render single-shoe previews matching anh1.jpg & anh2.jpg
    render_previews(right_obj)

    # 3. Mirror across X -> Left Flip-Flop, Apply Scale, Recalculate Normals Outside & QA
    left_obj, ucx_left = mirror_left_flip_flop(right_obj, ucx_right)
    run_mesh_qa(left_obj)

    # 4. Assemble Pair under Root_FlipFlop_Pair
    root_obj = assemble_pair_hierarchy(right_obj, left_obj)
    render_pair_qa_if_requested(root_obj)

    # 5. Clean scene (remove any temp cameras/lights) before saving & exporting
    clean_scene_for_export()

    # 6. Save clean .blend
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"[SAVE] Saved {BLEND_PATH}")

    # 7. Export clean glTF 2.0 Binary (.glb, +Y Up, visible visual meshes only so UCX doesn't occlude)
    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
        export_cameras=False,
        export_lights=False,
        use_visible=True,
    )
    print(f"[EXPORT] Exported {GLB_PATH}")

    # 8. Post-export GLB binary verification
    verify_exported_glb(GLB_PATH)

    print("=" * 68)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 68)


if __name__ == "__main__":
    main()
