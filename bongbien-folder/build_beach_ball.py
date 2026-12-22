"""
Blender 5.3 Python (bpy) Pipeline — 6-Panel Beach Ball (Quả bóng biển 6 múi)
Generates:
  1. beach_ball.blend        (clean asset at origin 0,0,0, no extra cameras/lights)
  2. beach_ball.glb          (glTF 2.0, +Y Up, KHR_materials_unlit)
  3. preview_turnaround.png  (2x3 grid: Front, Side, 3/4, Back, Bottom, Top; #FFFFFF bg)
  4. preview_3_4.png         (1024x1024 hero 3/4 render; #FFFFFF bg)

Usage:
  blender --background --python build_beach_ball.py
"""

import math
import os
import sys
import tempfile

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

# ==============================================================================
# CONFIGURATION & COLOR PALETTE (Exact sRGB HEX from spec/banh nuoc.txt)
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

OUT_BLEND = os.path.join(SCRIPT_DIR, "beach_ball.blend")
OUT_GLB = os.path.join(SCRIPT_DIR, "beach_ball.glb")
OUT_TURNAROUND = os.path.join(SCRIPT_DIR, "preview_turnaround.png")
OUT_3_4 = os.path.join(SCRIPT_DIR, "preview_3_4.png")

OBJECT_NAME = "BeachBall_Geo"
COLLECTION_NAME = "BeachBall_Asset"

RADIUS = 0.50            # Diameter = 1.00 m -> BBox 1.0 x 1.0 x 1.0 m
CAP_CENTER_R = 0.120     # Cap seam center radius (spec: 0.11m - 0.13m)
SEAM_WIDTH = 0.006       # Uniform 6.0 mm physical seam width (spec: 0.004m - 0.006m)

BODY_RINGS = 24          # Latitude quad rows between Top Cap Seam and Bottom Cap Seam
PANEL_SEGS = 10          # Even quad columns per color panel (center vertex on exact panel center)
SEAM_SEGS = 2            # 2 quad columns per meridian seam (center vertex on exact 60-deg meridian)
SECS_PER_SECTOR = PANEL_SEGS + SEAM_SEGS  # 12 -> 6 * 12 = 72 total circumferential segments

# Material slot definitions (index order)
PALETTE = [
    ("BeachBall_Mat_Red", "#D93B2B"),       # 0: Múi 1 (Đỏ)
    ("BeachBall_Mat_Yellow", "#E5BE39"),    # 1: Múi 3 (Vàng)
    ("BeachBall_Mat_Blue", "#3B7BD1"),      # 2: Múi 5 (Xanh dương)
    ("BeachBall_Mat_OffWhite", "#F5F5F5"),  # 3: Múi 2, 4, 6 (Trắng ngà)
    ("BeachBall_Mat_CapWhite", "#FFFFFF"),  # 4: Nắp cực trên/dưới (Trắng tinh)
    ("BeachBall_Mat_SeamGrey", "#E2E2E2"),  # 5: Đường chỉ nối (Xám nhạt)
]

MAT_RED = 0
MAT_YELLOW = 1
MAT_BLUE = 2
MAT_OFFWHITE = 3
MAT_CAPWHITE = 4
MAT_SEAMGREY = 5

# Counter-clockwise sector index k=0..5 starting from theta=0 deg (+X):
#   k=0:   0°.. 60° (center  30°, 2h)  -> Off-White
#   k=1:  60°..120° (center  90°, 12h) -> Red        (+Y)
#   k=2: 120°..180° (center 150°, 10h) -> Off-White
#   k=3: 180°..240° (center 210°, 8h)  -> Blue
#   k=4: 240°..300° (center 270°, 6h)  -> Off-White  (-Y, Front)
#   k=5: 300°..360° (center 330°, 4h)  -> Yellow
# Clockwise from Top (+Z) starting at 12h (+Y):
#   Red -> Off-White -> Yellow -> Off-White -> Blue -> Off-White
SECTOR_MATERIALS = [
    MAT_OFFWHITE,  # k=0 (2h)
    MAT_RED,       # k=1 (12h)
    MAT_OFFWHITE,  # k=2 (10h)
    MAT_BLUE,      # k=3 (8h)
    MAT_OFFWHITE,  # k=4 (6h)
    MAT_YELLOW,    # k=5 (4h)
]


# ==============================================================================
# COLOR UTILITIES (IEC 61966-2-1 sRGB <-> Linear)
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
# SCENE CLEANUP & MATERIAL CREATION
# ==============================================================================
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def create_unlit_material(name: str, hex_color: str) -> bpy.types.Material:
    """
    Create a flat unlit material using Blender's canonical glTF 2.0 unlit
    LightPath trick:
      LightPath(Is Camera Ray) -> MixShader(Transparent, Emission) -> Output
    Benefits:
      - Renders with exact flat sRGB color (zero shading, zero shadows, zero GI spill).
      - Automatically exported by Blender 5.3 io_scene_gltf2 as KHR_materials_unlit
        with exact linear baseColorFactor.
    """
    mat = bpy.data.materials.new(name=name)
    # In Blender 5.x, materials are node-based by default; keep fallback for older APIs
    if not mat.node_tree:
        mat.use_nodes = True

    nt = mat.node_tree
    nt.nodes.clear()

    rgba = hex_to_linear_rgba(hex_color)
    mat.diffuse_color = rgba  # Also matches in Workbench / Solid viewport

    node_out = nt.nodes.new("ShaderNodeOutputMaterial")
    node_out.location = (420, 0)

    node_mix = nt.nodes.new("ShaderNodeMixShader")
    node_mix.location = (200, 0)

    node_lp = nt.nodes.new("ShaderNodeLightPath")
    node_lp.location = (-80, 220)

    node_trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    node_trans.location = (-80, 0)

    node_emit = nt.nodes.new("ShaderNodeEmission")
    node_emit.location = (-80, -160)
    node_emit.inputs["Color"].default_value = rgba
    node_emit.inputs["Strength"].default_value = 1.0

    nt.links.new(node_lp.outputs["Is Camera Ray"], node_mix.inputs["Fac"])
    nt.links.new(node_trans.outputs["BSDF"], node_mix.inputs[1])
    nt.links.new(node_emit.outputs["Emission"], node_mix.inputs[2])
    nt.links.new(node_mix.outputs["Shader"], node_out.inputs["Surface"])

    return mat


# ==============================================================================
# MESH CONSTRUCTION (PURE-QUAD SPHERE, UNIFORM SEAMS, GRID-FILL CAPS)
# ==============================================================================
def build_beach_ball_mesh():
    bm = bmesh.new()

    # Exact polar angles for top/bottom cap seams (constant surface width SEAM_WIDTH)
    phi_cap_center = math.asin(CAP_CENTER_R / RADIUS)
    half_dphi = (SEAM_WIDTH * 0.5) / RADIUS
    phi_top_inner = phi_cap_center - half_dphi
    phi_top_outer = phi_cap_center + half_dphi
    phi_bot_outer = math.pi - phi_top_outer
    phi_bot_inner = math.pi - phi_top_inner

    # Latitude rings from top cap inner boundary down to bottom cap inner boundary
    # Ring 0: top cap inner
    # Ring 1 .. 1+BODY_RINGS: body rings (Ring 1 = top cap outer, Ring 1+BODY_RINGS = bot cap outer)
    # Ring 2+BODY_RINGS: bottom cap inner
    phis = [phi_top_inner]
    for i in range(BODY_RINGS + 1):
        t = i / BODY_RINGS
        phis.append(phi_top_outer + t * (phi_bot_outer - phi_top_outer))
    phis.append(phi_bot_inner)

    num_rings = len(phis)
    num_cols = 6 * SECS_PER_SECTOR  # 72
    sector_angle = math.pi / 3.0    # 60 degrees

    # 1. Create ring vertices
    rings = []
    for phi in phis:
        r = RADIUS * math.sin(phi)
        z = RADIUS * math.cos(phi)
        # Constant physical half-width (SEAM_WIDTH / 2) along this latitude circle
        dtheta = (SEAM_WIDTH * 0.5) / r

        ring_verts = []
        for k in range(6):
            th0 = k * sector_angle
            th_panel_start = th0 + dtheta
            th_panel_end = (k + 1) * sector_angle - dtheta

            # col 0: exact meridian center k * 60°
            thetas = [th0]
            # col 1 .. PANEL_SEGS+1: panel vertices from th_panel_start to th_panel_end
            for j in range(PANEL_SEGS + 1):
                u = j / PANEL_SEGS
                thetas.append(th_panel_start + u * (th_panel_end - th_panel_start))

            assert len(thetas) == SECS_PER_SECTOR
            for th in thetas:
                v = bm.verts.new((r * math.cos(th), r * math.sin(th), z))
                ring_verts.append(v)

        assert len(ring_verts) == num_cols
        rings.append(ring_verts)

    bm.verts.ensure_lookup_table()

    # 2. Create quad strips between consecutive latitude rings
    for ri in range(num_rings - 1):
        top_r = rings[ri]
        bot_r = rings[ri + 1]
        is_cap_seam_band = (ri == 0) or (ri == num_rings - 2)

        for ci in range(num_cols):
            ci_next = (ci + 1) % num_cols
            # Outward winding (counter-clockwise when viewed from outside)
            f = bm.faces.new((top_r[ci], bot_r[ci], bot_r[ci_next], top_r[ci_next]))
            f.smooth = True

            if is_cap_seam_band:
                f.material_index = MAT_SEAMGREY
            else:
                sector_idx = ci // SECS_PER_SECTOR
                local_col = ci % SECS_PER_SECTOR
                # local_col == 0 (right half of seam at k*60°)
                # local_col == 1..PANEL_SEGS (color panel)
                # local_col == PANEL_SEGS+1 (left half of seam at (k+1)*60°)
                if local_col == 0 or local_col == SECS_PER_SECTOR - 1:
                    f.material_index = MAT_SEAMGREY
                else:
                    f.material_index = SECTOR_MATERIALS[sector_idx]

    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # 3. Fill Top Cap and Bottom Cap with explicit 18x18 pure-quad spherical grid
    #    (4 * 18 = 72 perimeter vertices, aligned symmetrically with X and Y axes)
    def fill_spherical_quad_cap(ring_verts, is_top: bool):
        n = len(ring_verts)
        assert n % 4 == 0, "Cap ring vertex count must be divisible by 4"
        m = n // 4  # 18 quads per side -> 18 x 18 = 324 pure quads per cap
        r_inner = RADIUS * math.sin(phi_top_inner)
        sign = 1.0 if is_top else -1.0

        # Allocate (m+1) x (m+1) vertex grid
        grid = [[None for _ in range(m + 1)] for _ in range(m + 1)]

        # Map the 72 boundary vertices counter-clockwise around the square perimeter,
        # placing corners at indices 63 (~315°), 9 (~45°), 27 (~135°), 45 (~225°)
        # so the grid axes align cleanly with +X, +Y, -X, -Y.
        offset = n - (m // 2)  # 72 - 9 = 63 (~315°, bottom-right corner)
        # Right edge: ix = m, iy = 0 .. m-1
        for k in range(m):
            grid[k][m] = ring_verts[(offset + k) % n]
        # Top edge: iy = m, ix = m .. 1
        for k in range(m):
            grid[m][m - k] = ring_verts[(offset + m + k) % n]
        # Left edge: ix = 0, iy = m .. 1
        for k in range(m):
            grid[m - k][0] = ring_verts[(offset + 2 * m + k) % n]
        # Bottom edge: iy = 0, ix = 0 .. m-1
        for k in range(m):
            grid[0][k] = ring_verts[(offset + 3 * m + k) % n]

        # Create interior vertices using elliptical square-to-disk mapping
        interior_verts = []
        for iy in range(1, m):
            v_norm = (2.0 * iy / m) - 1.0
            for ix in range(1, m):
                u_norm = (2.0 * ix / m) - 1.0
                # Elliptical disk mapping keeps corner quads clean & low-skew
                dx = u_norm * math.sqrt(max(0.0, 1.0 - 0.5 * v_norm * v_norm))
                dy = v_norm * math.sqrt(max(0.0, 1.0 - 0.5 * u_norm * u_norm))
                x = dx * r_inner
                y = dy * r_inner
                z = sign * math.sqrt(max(0.0, RADIUS * RADIUS - x * x - y * y))
                vert = bm.verts.new((x, y, z))
                grid[iy][ix] = vert
                interior_verts.append(vert)

        # Create 18x18 = 324 pure quad faces
        for iy in range(m):
            for ix in range(m):
                v00 = grid[iy][ix]
                v10 = grid[iy][ix + 1]
                v11 = grid[iy + 1][ix + 1]
                v01 = grid[iy + 1][ix]
                verts_quad = (v00, v10, v11, v01) if is_top else (v00, v01, v11, v10)
                f = bm.faces.new(verts_quad)
                f.material_index = MAT_CAPWHITE
                f.smooth = True

        # Lightly relax interior vertices in XY for smooth quad transition to boundary
        for _ in range(4):
            bmesh.ops.smooth_vert(
                bm,
                verts=interior_verts,
                factor=0.35,
                use_axis_x=True,
                use_axis_y=True,
                use_axis_z=False,
            )

        # Re-project all interior vertices strictly onto the sphere surface R = 0.50m
        for v in interior_verts:
            r2 = v.co.x * v.co.x + v.co.y * v.co.y
            v.co.z = sign * math.sqrt(max(0.0, RADIUS * RADIUS - r2))

        # Exact pole center vertex at (0, 0, ±RADIUS)
        center_v = grid[m // 2][m // 2]
        center_v.co = Vector((0.0, 0.0, sign * RADIUS))

    fill_spherical_quad_cap(rings[0], is_top=True)
    fill_spherical_quad_cap(rings[-1], is_top=False)

    # 4. QA Cleanup: Merge by Distance & Recalculate Outward Normals
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

    # 5. Generate clean non-overlapping UVMap (spherical for body, planar disks for caps)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        if f.material_index == MAT_CAPWHITE:
            # Map Top Cap into upper-right island, Bottom Cap into lower-right island
            is_top_face = f.calc_center_median().z > 0.0
            cx, cy = (0.85, 0.75) if is_top_face else (0.85, 0.25)
            scale = 0.12 / CAP_CENTER_R
            for loop in f.loops:
                co = loop.vert.co
                loop[uv_layer].uv = (cx + co.x * scale, cy + co.y * scale)
        else:
            # Cylindrical/spherical projection mapped into [0.02..0.70] x [0.02..0.98]
            # Handle wrap-around at theta = 0 / 2*pi cleanly per face
            thetas = []
            for loop in f.loops:
                co = loop.vert.co
                th = math.atan2(co.y, co.x)
                if th < 0.0:
                    th += 2.0 * math.pi
                thetas.append(th)
            if max(thetas) - min(thetas) > math.pi:
                thetas = [th + 2.0 * math.pi if th < math.pi else th for th in thetas]

            for loop, th in zip(f.loops, thetas):
                co = loop.vert.co
                phi = math.acos(max(-1.0, min(1.0, co.z / RADIUS)))
                u = 0.02 + (th / (2.0 * math.pi)) * 0.68
                v = 0.02 + (1.0 - phi / math.pi) * 0.96
                loop[uv_layer].uv = (u, v)

    # 6. Validate Topology QA before writing to Blender Mesh
    non_manifold = [e for e in bm.edges if not e.is_manifold]
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    tris = [f for f in bm.faces if len(f.verts) < 4]
    flipped = [f for f in bm.faces if f.normal.dot(f.calc_center_median()) <= 0.0]

    print("=== TOPOLOGY QA REPORT ===")
    print(f"Vertices      : {len(bm.verts)}")
    print(f"Edges         : {len(bm.edges)}")
    print(f"Faces (Quads) : {len(bm.faces)}")
    print(f"Triangles     : {len(tris)}")
    print(f"N-gons        : {len(ngons)}")
    print(f"Non-manifold  : {len(non_manifold)}")
    print(f"Flipped norms : {len(flipped)}")

    assert len(non_manifold) == 0, f"Found {len(non_manifold)} non-manifold edges!"
    assert len(ngons) == 0, f"Found {len(ngons)} N-gons!"
    assert len(tris) == 0, f"Found {len(tris)} triangles (expected 100% pure quads)!"
    assert len(flipped) == 0, f"Found {len(flipped)} flipped normals!"

    # Create Blender Mesh & Object
    mesh = bpy.data.meshes.new(OBJECT_NAME)
    bm.to_mesh(mesh)
    bm.free()

    # Ensure smooth shading on all polygons
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    # Attach 6 unlit materials
    for mat_name, hex_code in PALETTE:
        mat = create_unlit_material(mat_name, hex_code)
        mesh.materials.append(mat)

    obj = bpy.data.objects.new(OBJECT_NAME, mesh)

    # Put asset in dedicated clean collection
    col = bpy.data.collections.new(COLLECTION_NAME)
    bpy.context.scene.collection.children.link(col)
    col.objects.link(obj)

    # Ensure Origin (0,0,0), Rotation (0,0,0), Scale (1,1,1) & Apply All Transforms
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.context.view_layer.update()

    # Verify Bounding Box & Transforms
    dims = obj.dimensions
    bbox_corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    bmin = Vector((min(v.x for v in bbox_corners), min(v.y for v in bbox_corners), min(v.z for v in bbox_corners)))
    bmax = Vector((max(v.x for v in bbox_corners), max(v.y for v in bbox_corners), max(v.z for v in bbox_corners)))

    print(f"Origin        : {tuple(round(c, 6) for c in obj.location)}")
    print(f"Rotation      : {tuple(round(c, 6) for c in obj.rotation_euler)}")
    print(f"Scale         : {tuple(round(c, 6) for c in obj.scale)}")
    print(f"BBox Min      : {tuple(round(c, 6) for c in bmin)}")
    print(f"BBox Max      : {tuple(round(c, 6) for c in bmax)}")
    print(f"Dimensions    : {tuple(round(c, 6) for c in dims)}")

    for axis_name, val in zip(("X", "Y", "Z"), dims):
        assert abs(val - 1.0) < 1e-4, f"Dimension {axis_name} = {val:.6f} != 1.0000!"
    for axis_name, mn, mx in zip(("X", "Y", "Z"), bmin, bmax):
        assert abs(mn + 0.5) < 1e-4 and abs(mx - 0.5) < 1e-4, (
            f"BBox {axis_name} [{mn:.6f}, {mx:.6f}] not centered at [-0.5, +0.5]!"
        )

    # Verify clockwise 6-panel order from Top (+Z) at equator (z ≈ 0)
    print("=== PANEL ORDER QA (CLOCKWISE FROM +Z TOP) ===")
    test_angles_deg = [
        ("12h (+Y)  Red", 90.0, MAT_RED),
        (" 2h       Off-White", 30.0, MAT_OFFWHITE),
        (" 4h       Yellow", -30.0, MAT_YELLOW),
        (" 6h (-Y)  Off-White", -90.0, MAT_OFFWHITE),
        (" 8h       Blue", -150.0, MAT_BLUE),
        ("10h       Off-White", 150.0, MAT_OFFWHITE),
    ]
    for label, deg, expected_mat in test_angles_deg:
        rad = math.radians(deg)
        target = Vector((RADIUS * math.cos(rad), RADIUS * math.sin(rad), 0.0))
        nearest_poly = min(mesh.polygons, key=lambda p: (p.center - target).length_squared)
        actual_mat = nearest_poly.material_index
        actual_name = PALETTE[actual_mat][0]
        print(f"  {label:22s} -> {actual_name} ({PALETTE[actual_mat][1]})")
        assert actual_mat == expected_mat, (
            f"Panel mismatch at {label}: expected {PALETTE[expected_mat][0]}, got {actual_name}"
        )

    return obj


# ==============================================================================
# COLOR MANAGEMENT, SAVE .BLEND & EXPORT .GLB
# ==============================================================================
def configure_standard_srgb(scene):
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def save_clean_blend(filepath: str):
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=filepath)
    print(f"Saved clean .blend -> {filepath}")


def export_glb(obj, filepath: str):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bpy.ops.export_scene.gltf(
        filepath=filepath,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
    )
    print(f"Exported glTF 2.0 .glb -> {filepath}")


# ==============================================================================
# RENDERING PREVIEWS (ZERO SHADOWS, PURE #FFFFFF BG, EXACT sRGB)
# ==============================================================================
def setup_flat_render_scene(scene):
    configure_standard_srgb(scene)

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.transparent_max_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.render.film_transparent = False
    scene.render.resolution_percentage = 100
    scene.render.dither_intensity = 0.0  # Zero dither noise for bit-exact sRGB flat colors

    # Pure #FFFFFF flat background world
    world = bpy.data.worlds.new("FlatWhiteWorld")
    scene.world = world
    if not world.node_tree:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    w_out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])


def make_camera(name: str, lens: float = 85.0):
    cam_data = bpy.data.cameras.new(name)
    cam_data.type = "PERSP"
    cam_data.lens = lens
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    return cam_obj


def aim_camera(cam_obj, location: Vector, target: Vector, up_vec: Vector):
    """Set camera transform looking from location -> target with explicit world up vector."""
    forward = (target - location).normalized()
    right = forward.cross(up_vec).normalized()
    true_up = right.cross(forward).normalized()
    # Blender camera looks along local -Z, +X is right, +Y is up
    rot_mat = Matrix((
        (right.x, true_up.x, -forward.x, 0.0),
        (right.y, true_up.y, -forward.y, 0.0),
        (right.z, true_up.z, -forward.z, 0.0),
        (0.0,     0.0,       0.0,        1.0),
    ))
    cam_obj.matrix_world = Matrix.Translation(location) @ rot_mat


def spherical_camera_pos(center: Vector, dist: float, azim_deg: float, elev_deg: float) -> Vector:
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    x = dist * math.cos(el) * math.cos(az)
    y = dist * math.cos(el) * math.sin(az)
    z = dist * math.sin(el)
    return center + Vector((x, y, z))


def load_png_as_rgba_array(filepath: str) -> np.ndarray:
    img = bpy.data.images.load(filepath)
    w, h = img.size[0], img.size[1]
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    return arr.reshape((h, w, 4))


def save_rgba_array_as_png(arr: np.ndarray, filepath: str):
    h, w, _ = arr.shape
    img = bpy.data.images.new("TurnaroundComposite", width=w, height=h, alpha=False)
    img.colorspace_settings.name = "sRGB"
    img.pixels.foreach_set(arr.ravel())
    img.filepath_raw = filepath
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def render_previews(obj):
    scene = bpy.context.scene
    setup_flat_render_scene(scene)

    # Per spec: when rendering preview on flat ground, lift object by +0.50m
    # so the bottom touches Z = 0.0 cleanly (note: .blend & .glb already saved at 0,0,0)
    obj.location = (0.0, 0.0, RADIUS)
    bpy.context.view_layer.update()

    center = Vector((0.0, 0.0, RADIUS))
    cam = make_camera("PreviewCamera", lens=85.0)
    scene.camera = cam

    dist = 2.85  # Ball fills ~83% of square frame with clean white margin

    # 6 turnaround views (2 rows x 3 cols matching anh2.jpg layout):
    # Row 1 (top):    Front, Side, 3/4
    # Row 2 (bottom): Back,  Bottom, Top
    views = [
        # (name, row_from_top, col, location, up_vec)
        (
            "Front",
            0,
            0,
            spherical_camera_pos(center, dist, azim_deg=-90.0, elev_deg=34.0),
            Vector((0.0, 0.0, 1.0)),
        ),
        (
            "Side",
            0,
            1,
            spherical_camera_pos(center, dist, azim_deg=-30.0, elev_deg=15.0),
            Vector((0.0, 0.0, 1.0)),
        ),
        (
            "3_4",
            0,
            2,
            spherical_camera_pos(center, dist, azim_deg=20.0, elev_deg=42.0),
            Vector((0.0, 0.0, 1.0)),
        ),
        (
            "Back",
            1,
            0,
            spherical_camera_pos(center, dist, azim_deg=90.0, elev_deg=15.0),
            Vector((0.0, 0.0, 1.0)),
        ),
        (
            "Bottom",
            1,
            1,
            center + Vector((0.0, 0.0, -dist)),
            Vector((0.0, -1.0, 0.0)),  # Red at 6h matching anh2.jpg Bottom panel
        ),
        (
            "Top",
            1,
            2,
            center + Vector((0.0, 0.0, dist)),
            Vector((0.0, 1.0, 0.0)),   # Red at 12h, clockwise matching anh2.jpg Top panel
        ),
    ]

    tile_size = 600
    scene.render.resolution_x = tile_size
    scene.render.resolution_y = tile_size

    # Blender image buffer origin is bottom-left: row 0 = bottom, row 1 = top
    grid = np.ones((tile_size * 2, tile_size * 3, 4), dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        for view_name, row_top, col, loc, up_vec in views:
            aim_camera(cam, loc, center, up_vec)
            tile_path = os.path.join(tmpdir, f"tile_{view_name}.png")
            scene.render.filepath = tile_path
            bpy.ops.render.render(write_still=True)

            tile_arr = load_png_as_rgba_array(tile_path)
            # Convert top-down row index (0=top, 1=bottom) to bottom-up numpy slice
            y0 = (1 - row_top) * tile_size
            x0 = col * tile_size
            grid[y0 : y0 + tile_size, x0 : x0 + tile_size, :] = tile_arr
            print(f"Rendered turnaround tile: {view_name}")

    save_rgba_array_as_png(grid, OUT_TURNAROUND)
    print(f"Saved 2x3 turnaround -> {OUT_TURNAROUND} ({tile_size * 3}x{tile_size * 2})")

    # Render standalone 1024x1024 hero 3/4 preview
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    hero_loc = spherical_camera_pos(center, dist, azim_deg=20.0, elev_deg=42.0)
    aim_camera(cam, hero_loc, center, Vector((0.0, 0.0, 1.0)))
    scene.render.filepath = OUT_3_4
    bpy.ops.render.render(write_still=True)
    print(f"Saved 3/4 hero render -> {OUT_3_4} (1024x1024)")


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    print("============================================================")
    print("  BEACH BALL 3D PIPELINE (BLENDER 5.3 + PYTHON BPY)")
    print("============================================================")
    reset_scene()
    configure_standard_srgb(bpy.context.scene)

    obj = build_beach_ball_mesh()
    save_clean_blend(OUT_BLEND)
    export_glb(obj, OUT_GLB)
    render_previews(obj)

    print("============================================================")
    print("  PIPELINE COMPLETED SUCCESSFULLY!")
    print("============================================================")


if __name__ == "__main__":
    main()
