"""Shared headless Blender 5.1 modeling, material, UV, Cycles lightmap baking, and GLB utilities."""

from __future__ import annotations

import math
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

TEX_MAX_SIZE = 512
BAKE_RES = 512
BAKE_SAMPLES = 40


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_smooth_with_bevel(obj: bpy.types.Object, width: float = 0.012, segments: int = 2) -> None:
    if obj.type != "MESH":
        return
    for poly in obj.data.polygons:
        poly.use_smooth = True
    bev = obj.modifiers.new(name="Bevel", type="BEVEL")
    bev.width = width
    bev.segments = segments
    bev.limit_method = "ANGLE"
    bev.angle_limit = math.radians(30.0)


def apply_box_uv(obj: bpy.types.Object, scale: float = 1.0) -> None:
    """Assign world-space cubic UV coordinates on channel 0 ('UVMap')."""
    if obj.type != "MESH":
        return
    mesh = obj.data
    uv_layer = mesh.uv_layers["UVMap"] if "UVMap" in mesh.uv_layers else mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = uv_layer
    mw = obj.matrix_world
    for poly in mesh.polygons:
        n = (mw.to_3x3() @ poly.normal).normalized()
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop_idx in poly.loop_indices:
            v_world = mw @ mesh.vertices[mesh.loops[loop_idx].vertex_index].co
            if az >= ax and az >= ay:
                u, v = v_world.x * scale, v_world.y * scale
            elif ax >= ay and ax >= az:
                u, v = v_world.y * scale, v_world.z * scale
            else:
                u, v = v_world.x * scale, v_world.z * scale
            uv_layer.data[loop_idx].uv = (u, v)


def load_image_scaled(
    path: Path,
    colorspace: str = "sRGB",
    max_dim: int = TEX_MAX_SIZE,
    brightness_gain: float = 1.0,
) -> bpy.types.Image:
    """Load and downscale image to <= max_dim; optionally brighten RGB pixels directly for glTF."""
    key_name = f"{path.name}__{max_dim}__{brightness_gain:.2f}"
    if key_name in bpy.data.images:
        return bpy.data.images[key_name]
    img = bpy.data.images.load(str(path), check_existing=False)
    img.name = key_name
    img.colorspace_settings.name = colorspace
    w, h = img.size
    if w > max_dim or h > max_dim:
        scale_ratio = max_dim / float(max(w, h))
        img.scale(max(1, int(round(w * scale_ratio))), max(1, int(round(h * scale_ratio))))
    if abs(brightness_gain - 1.0) > 1e-3:
        arr = np.array(img.pixels[:], dtype=np.float32).reshape((-1, 4))
        arr[:, :3] = np.clip(arr[:, :3] * float(brightness_gain), 0.0, 1.0)
        img.pixels[:] = arr.ravel().tolist()
    img.pack()
    return img


def fit_planar_uv(obj: bpy.types.Object, normal_axis: str = "Y") -> None:
    """Stretch UV0 to [0, 1] x [0, 1] over the object's front plane for artwork canvases."""
    if obj.type != "MESH":
        return
    mesh = obj.data
    uv_layer = mesh.uv_layers["UVMap"] if "UVMap" in mesh.uv_layers else mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = uv_layer
    xs = [v.co.x for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    zs = [v.co.z for v in mesh.vertices]
    span_x = max(1e-5, max(xs) - min(xs))
    span_y = max(1e-5, max(ys) - min(ys))
    span_z = max(1e-5, max(zs) - min(zs))
    min_x, min_y, min_z = min(xs), min(ys), min(zs)

    for poly in mesh.polygons:
        for loop_idx in poly.loop_indices:
            co = mesh.vertices[mesh.loops[loop_idx].vertex_index].co
            if normal_axis == "X":
                u = (co.y - min_y) / span_y
                v = (co.z - min_z) / span_z
            elif normal_axis == "Z":
                u = (co.x - min_x) / span_x
                v = (co.y - min_y) / span_y
            else:
                u = (co.x - min_x) / span_x
                v = (co.z - min_z) / span_z
            uv_layer.data[loop_idx].uv = (u, v)


def make_procedural_tile_material(
    name: str,
    base_rgb: tuple[float, float, float] = (0.82, 0.80, 0.77),
    grout_rgb: tuple[float, float, float] = (0.58, 0.56, 0.54),
    grid_count: int = 4,
    tex_res: int = 1024,
    roughness_tile: float = 0.42,
) -> bpy.types.Material:
    """Create a procedural 1K matte porcelain/ceramic tile material with diffuse, normal, and roughness maps."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]

    y, x = np.mgrid[0:tex_res, 0:tex_res].astype(np.float32) / float(tex_res)
    gx = (x * grid_count) % 1.0
    gy = (y * grid_count) % 1.0
    tile_ix = np.floor(x * grid_count) + 7.0 * np.floor(y * grid_count)
    tile_var = (np.sin(tile_ix * 12.9898) * 43758.5453) % 1.0
    micro = np.sin(x * 130.0) * np.cos(y * 130.0) * 0.012 + np.sin(x * 47.0 + y * 31.0) * 0.014

    grout_w = 0.022
    is_grout = (gx < grout_w) | (gx > 1.0 - grout_w) | (gy < grout_w) | (gy > 1.0 - grout_w)

    rgb = np.zeros((tex_res, tex_res, 4), dtype=np.float32)
    for c in range(3):
        tile_col = base_rgb[c] + (tile_var - 0.5) * 0.03 + micro
        rgb[:, :, c] = np.clip(np.where(is_grout, grout_rgb[c], tile_col), 0.0, 1.0)
    rgb[:, :, 3] = 1.0

    col_img = bpy.data.images.new(f"{name}_Col", width=tex_res, height=tex_res, alpha=False)
    col_img.colorspace_settings.name = "sRGB"
    col_img.pixels[:] = rgb.ravel().tolist()
    col_img.pack()

    # Subtle normal map across tile bevel edges into grout joints
    height = np.where(is_grout, 0.0, 1.0).astype(np.float32)
    dhdx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dhdy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx = np.clip(-dhdx * 0.35 + 0.5, 0.0, 1.0)
    ny = np.clip(-dhdy * 0.35 + 0.5, 0.0, 1.0)
    nor_rgba = np.ones((tex_res, tex_res, 4), dtype=np.float32)
    nor_rgba[:, :, 0] = nx
    nor_rgba[:, :, 1] = ny
    nor_rgba[:, :, 2] = 0.96
    nor_img = bpy.data.images.new(f"{name}_Nor", width=tex_res, height=tex_res, alpha=False)
    nor_img.colorspace_settings.name = "Non-Color"
    nor_img.pixels[:] = nor_rgba.ravel().tolist()
    nor_img.pack()

    rough_arr = np.where(is_grout, 0.90, roughness_tile + micro * 1.5).astype(np.float32)
    r_rgba = np.ones((tex_res, tex_res, 4), dtype=np.float32)
    r_rgba[:, :, 0] = np.clip(rough_arr, 0.15, 0.96)
    r_rgba[:, :, 1] = r_rgba[:, :, 0]
    r_rgba[:, :, 2] = r_rgba[:, :, 0]
    r_img = bpy.data.images.new(f"{name}_Rough", width=tex_res, height=tex_res, alpha=False)
    r_img.colorspace_settings.name = "Non-Color"
    r_img.pixels[:] = r_rgba.ravel().tolist()
    r_img.pack()

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.image = col_img
    t_nor = nt.nodes.new("ShaderNodeTexImage")
    t_nor.image = nor_img
    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = r_img
    n_map = nt.nodes.new("ShaderNodeNormalMap")
    n_map.inputs["Strength"].default_value = 0.45

    nt.links.new(uv.outputs["UV"], t_col.inputs["Vector"])
    nt.links.new(t_col.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(uv.outputs["UV"], t_nor.inputs["Vector"])
    nt.links.new(t_nor.outputs["Color"], n_map.inputs["Color"])
    nt.links.new(n_map.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    return mat


def make_procedural_art_material(name: str, motif: str = "sage_horizon", tex_res: int = 512) -> bpy.types.Material:
    """Create procedural minimalist canvas artwork (project-authored) with woven linen micro-grain."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]

    y, x = np.mgrid[0:tex_res, 0:tex_res].astype(np.float32) / float(tex_res)
    canvas = np.ones((tex_res, tex_res, 3), dtype=np.float32) * np.array([0.93, 0.90, 0.84], dtype=np.float32)

    if motif == "sage_horizon":
        # Warm ivory sky, olive/sage rolling hills, muted terracotta sun circle
        canvas[:, :] = np.array([0.92, 0.90, 0.85], dtype=np.float32)
        sun = ((x - 0.68) ** 2 + (y - 0.70) ** 2) < 0.017
        canvas[sun] = np.array([0.78, 0.47, 0.34], dtype=np.float32)
        hill_far = y < (0.48 + 0.09 * np.sin(x * 4.2 + 0.4))
        canvas[hill_far] = np.array([0.46, 0.56, 0.54], dtype=np.float32)
        hill_near = y < (0.30 + 0.07 * np.cos(x * 3.8))
        canvas[hill_near] = np.array([0.24, 0.36, 0.39], dtype=np.float32)
    elif motif == "bauhaus_terracotta":
        # Geometric warm sand background with ochre arch, charcoal line & terracotta sun/disc
        canvas[:, :] = np.array([0.91, 0.87, 0.80], dtype=np.float32)
        arch_rect = (x > 0.16) & (x < 0.56) & (y > 0.14) & (y < 0.58)
        arch_cap = ((x - 0.36) ** 2 + (y - 0.58) ** 2) < 0.20 ** 2
        canvas[arch_rect | arch_cap] = np.array([0.68, 0.35, 0.24], dtype=np.float32)
        circle = ((x - 0.68) ** 2 + (y - 0.62) ** 2) < 0.18 ** 2
        canvas[circle] = np.array([0.82, 0.61, 0.30], dtype=np.float32)
        bar = (x > 0.52) & (x < 0.84) & (y > 0.20) & (y < 0.34)
        canvas[bar] = np.array([0.19, 0.23, 0.28], dtype=np.float32)
    elif motif == "nordic_cobalt":
        canvas[:, :] = np.array([0.90, 0.89, 0.86], dtype=np.float32)
        band = (y > 0.44) & (y < 0.46) & (x > 0.12) & (x < 0.88)
        disc1 = ((x - 0.38) ** 2 + (y - 0.54) ** 2) < 0.22 ** 2
        disc2 = ((x - 0.64) ** 2 + (y - 0.38) ** 2) < 0.15 ** 2
        canvas[disc1] = np.array([0.21, 0.32, 0.48], dtype=np.float32)
        canvas[disc2] = np.array([0.72, 0.48, 0.34], dtype=np.float32)
        canvas[band] = np.array([0.15, 0.17, 0.20], dtype=np.float32)
    else:  # botanical_arch
        canvas[:, :] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
        arch = ((x > 0.24) & (x < 0.76) & (y > 0.12) & (y < 0.60)) | (((x - 0.50) ** 2 + (y - 0.60) ** 2) < 0.26 ** 2)
        canvas[arch] = np.array([0.79, 0.82, 0.76], dtype=np.float32)
        stem = (np.abs(x - (0.50 + 0.04 * np.sin(y * 5.0))) < 0.010) & (y > 0.15) & (y < 0.78)
        canvas[stem] = np.array([0.23, 0.33, 0.25], dtype=np.float32)
        for ly, side in ((0.30, -1), (0.42, 1), (0.54, -1), (0.65, 1)):
            leaf = (((x - (0.50 + side * 0.10)) / 0.11) ** 2 + ((y - ly) / 0.045) ** 2) < 1.0
            canvas[leaf] = np.array([0.28, 0.42, 0.31], dtype=np.float32)

    # Inner passe-partout cream border & woven canvas grain
    border = (x < 0.06) | (x > 0.94) | (y < 0.06) | (y > 0.94)
    canvas[border] = np.array([0.94, 0.93, 0.90], dtype=np.float32)
    weave = (np.sin(x * 360.0) * 0.010 + np.cos(y * 360.0) * 0.010)[:, :, None]
    canvas = np.clip(canvas + weave, 0.0, 1.0)

    rgba = np.ones((tex_res, tex_res, 4), dtype=np.float32)
    rgba[:, :, :3] = canvas
    img = bpy.data.images.new(f"{name}_Img", width=tex_res, height=tex_res, alpha=False)
    img.colorspace_settings.name = "sRGB"
    img.pixels[:] = rgba.ravel().tolist()
    img.pack()

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.80
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def make_pbr_material(
    name: str,
    tex_dir: Path | None = None,
    col_file: str | None = None,
    nor_file: str | None = None,
    arm_file: str | None = None,
    base_color: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0),
    roughness: float = 0.65,
    metallic: float = 0.0,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
    alpha: float = 1.0,
    brightness_gain: float = 1.0,
    max_tex_dim: int = TEX_MAX_SIZE,
) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if alpha < 1.0:
        mat.blend_method = "BLEND"
        bsdf.inputs["Alpha"].default_value = alpha
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if tex_dir is not None and col_file is not None:
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = "UVMap"

        tex_col = nt.nodes.new("ShaderNodeTexImage")
        tex_col.image = load_image_scaled(tex_dir / col_file, "sRGB", max_dim=max_tex_dim, brightness_gain=brightness_gain)
        nt.links.new(uv.outputs["UV"], tex_col.inputs["Vector"])
        nt.links.new(tex_col.outputs["Color"], bsdf.inputs["Base Color"])

        if nor_file is not None:
            tex_nor = nt.nodes.new("ShaderNodeTexImage")
            tex_nor.image = load_image_scaled(tex_dir / nor_file, "Non-Color", max_dim=max_tex_dim)
            nor_map = nt.nodes.new("ShaderNodeNormalMap")
            nor_map.inputs["Strength"].default_value = 0.50
            nt.links.new(uv.outputs["UV"], tex_nor.inputs["Vector"])
            nt.links.new(tex_nor.outputs["Color"], nor_map.inputs["Color"])
            nt.links.new(nor_map.outputs["Normal"], bsdf.inputs["Normal"])

        if arm_file is not None:
            tex_arm = nt.nodes.new("ShaderNodeTexImage")
            tex_arm.image = load_image_scaled(tex_dir / arm_file, "Non-Color", max_dim=max_tex_dim)
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(uv.outputs["UV"], tex_arm.inputs["Vector"])
            nt.links.new(tex_arm.outputs["Color"], sep.inputs["Color"])
            nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
            nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    return mat


def add_box(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: bpy.types.Material,
    room: str,
    bevel: float = 0.01,
    uv_scale: float = 0.5,
    bake: bool = True,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    if bevel > 0.0:
        set_smooth_with_bevel(obj, width=bevel, segments=2)
    bpy.context.view_layer.update()
    apply_box_uv(obj, scale=uv_scale)
    obj["room"] = room
    obj["bake_lightmap"] = bake
    if parent is not None:
        obj.parent = parent
    return obj


def add_cylinder(
    name: str,
    location: tuple[float, float, float],
    radius: float,
    depth: float,
    mat: bpy.types.Material,
    room: str,
    vertices: int = 20,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bake: bool = True,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    for p in obj.data.polygons:
        p.use_smooth = True
    obj.data.materials.append(mat)
    apply_box_uv(obj, scale=1.0)
    obj["room"] = room
    obj["bake_lightmap"] = bake
    if parent is not None:
        obj.parent = parent
    return obj


def add_pleated_curtain(
    name: str,
    center: tuple[float, float, float],
    span_width: float,
    height: float,
    depth: float,
    mat: bpy.types.Material,
    room: str,
    axis: str = "Y",
    pleats: int = 7,
    bake: bool = True,
) -> bpy.types.Object:
    """Create sinusoidal pleated fabric curtain panel along X or Y axis."""
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = center

    bm = bmesh.new()
    segs_u = pleats * 6
    segs_z = 6
    verts_front: list[list[bmesh.types.BMVert]] = []
    verts_back: list[list[bmesh.types.BMVert]] = []
    half_t = 0.012

    for iz in range(segs_z + 1):
        fz = (iz / segs_z) - 0.5
        z = fz * height
        # Subtle outward drape taper toward bottom hem
        drape = 1.0 + (0.5 - fz) * 0.14
        row_f = []
        row_b = []
        for iu in range(segs_u + 1):
            fu = (iu / segs_u) - 0.5
            w_coord = fu * span_width
            wave = math.sin(iu / segs_u * pleats * math.pi * 2.0) * (depth * 0.45) * drape
            if axis == "Y":
                row_f.append(bm.verts.new((wave + half_t, w_coord, z)))
                row_b.append(bm.verts.new((wave - half_t, w_coord, z)))
            else:
                row_f.append(bm.verts.new((w_coord, wave + half_t, z)))
                row_b.append(bm.verts.new((w_coord, wave - half_t, z)))
        verts_front.append(row_f)
        verts_back.append(row_b)

    for iz in range(segs_z):
        for iu in range(segs_u):
            bm.faces.new((verts_front[iz][iu], verts_front[iz][iu + 1], verts_front[iz + 1][iu + 1], verts_front[iz + 1][iu]))
            bm.faces.new((verts_back[iz][iu + 1], verts_back[iz][iu], verts_back[iz + 1][iu], verts_back[iz + 1][iu + 1]))

    # Side & end caps
    for iz in range(segs_z):
        bm.faces.new((verts_back[iz][0], verts_front[iz][0], verts_front[iz + 1][0], verts_back[iz + 1][0]))
        bm.faces.new((verts_front[iz][-1], verts_back[iz][-1], verts_back[iz + 1][-1], verts_front[iz + 1][-1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    for p in mesh.polygons:
        p.use_smooth = True
    mesh.materials.append(mat)
    bpy.context.view_layer.update()
    apply_box_uv(obj, scale=1.0)
    obj["room"] = room
    obj["bake_lightmap"] = bake
    return obj


def add_ceiling_fan(
    prefix: str,
    location: tuple[float, float, float],
    room: str,
    steel_mat: bpy.types.Material,
    wood_mat: bpy.types.Material,
    ceiling_mat: bpy.types.Material,
    drop_z: float = 2.66,
) -> bpy.types.Object:
    """Create ceiling fan canopy, rod, and animated Rotor pivot at Z=drop_z."""
    cx, cy, cz_ceil = location
    add_cylinder(f"{prefix}_Canopy", (cx, cy, cz_ceil - 0.03), 0.08, 0.05, steel_mat, room=room, bake=False)
    rod_len = cz_ceil - drop_z
    add_cylinder(f"{prefix}_Rod", (cx, cy, drop_z + rod_len * 0.5), 0.016, rod_len, steel_mat, room=room, bake=False)

    rotor = bpy.data.objects.new(f"{prefix}_Rotor", None)
    bpy.context.collection.objects.link(rotor)
    rotor.location = (cx, cy, drop_z)
    rotor["room"] = room

    add_cylinder(f"{prefix}_Hub", (0.0, 0.0, 0.0), 0.13, 0.09, steel_mat, room=room, bake=False, parent=rotor)
    add_cylinder(f"{prefix}_Cap", (0.0, 0.0, -0.05), 0.085, 0.02, ceiling_mat, room=room, bake=False, parent=rotor)
    for b_idx in range(5):
        ang = (2.0 * math.pi * b_idx) / 5.0
        bx = math.cos(ang) * 0.44
        by = math.sin(ang) * 0.44
        add_box(
            f"{prefix}_Blade_{b_idx}",
            (bx, by, 0.0),
            (0.62, 0.14, 0.014),
            wood_mat,
            room=room,
            bevel=0.004,
            bake=False,
            rotation=(math.radians(8.0), 0.0, ang),
            parent=rotor,
        )
    return rotor


def pack_lightmap_and_bake(
    room_objs: list[bpy.types.Object],
    day_out: Path,
    night_out: Path,
    setup_lights_fn,
    bake_res: int = BAKE_RES,
) -> tuple[float, float]:
    """Apply modifiers, pack shared UV1 LightMap, bake day & night irradiance maps, then merge by material."""
    bake_objs = [o for o in room_objs if o.type == "MESH" and o.get("bake_lightmap", False)]
    if not bake_objs:
        return 0.0, 0.0

    bpy.ops.object.select_all(action="DESELECT")
    for obj in bake_objs:
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        for mod in list(obj.modifiers):
            bpy.ops.object.modifier_apply(modifier=mod.name)
        obj.select_set(False)

    for obj in bake_objs:
        lm_uv = obj.data.uv_layers["LightMap"] if "LightMap" in obj.data.uv_layers else obj.data.uv_layers.new(name="LightMap")
        obj.data.uv_layers.active = lm_uv
        obj.select_set(True)

    bpy.context.view_layer.objects.active = bake_objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")
    for obj in bake_objs:
        obj.data.uv_layers.active = obj.data.uv_layers["UVMap"]
        obj.select_set(False)

    def _run_bake(mode: str, out_path: Path) -> float:
        lights = setup_lights_fn(mode)
        t0 = time.perf_counter()
        img = bpy.data.images.new(name=f"LM_{out_path.stem}", width=bake_res, height=bake_res, alpha=False, float_buffer=False)
        created: list[tuple[bpy.types.NodeTree, bpy.types.Node]] = []
        seen_mats: set[bpy.types.Material] = set()
        for obj in bake_objs:
            for mat in obj.data.materials:
                if mat is None or mat in seen_mats:
                    continue
                seen_mats.add(mat)
                nt = mat.node_tree
                node = nt.nodes.new("ShaderNodeTexImage")
                node.name = "TEMP_BAKE_TARGET"
                node.image = img
                uv_node = nt.nodes.new("ShaderNodeUVMap")
                uv_node.name = "TEMP_BAKE_UV"
                uv_node.uv_map = "LightMap"
                nt.links.new(uv_node.outputs["UV"], node.inputs["Vector"])
                for n in nt.nodes:
                    n.select = False
                node.select = True
                nt.nodes.active = node
                created.append((nt, node))
                created.append((nt, uv_node))

        bpy.ops.object.select_all(action="DESELECT")
        for obj in bake_objs:
            obj.data.uv_layers.active = obj.data.uv_layers["LightMap"]
            obj.select_set(True)
        bpy.context.view_layer.objects.active = bake_objs[0]

        scene = bpy.context.scene
        scene.render.bake.use_clear = True
        scene.render.bake.margin = 4
        scene.render.bake.use_pass_direct = True
        scene.render.bake.use_pass_indirect = True
        scene.render.bake.use_pass_color = False
        bpy.ops.object.bake(type="DIFFUSE")

        arr = np.array(img.pixels[:], dtype=np.float32).reshape((bake_res, bake_res, 4))
        rgb = arr[:, :, :3].copy()
        valid = (rgb.max(axis=2) > 0.002).astype(np.float32)
        for _ in range(3):
            acc = np.zeros_like(rgb)
            wsum = np.zeros((bake_res, bake_res, 1), dtype=np.float32)
            for dy, wy in ((-1, 0.25), (0, 0.5), (1, 0.25)):
                for dx, wx in ((-1, 0.25), (0, 0.5), (1, 0.25)):
                    w = wx * wy
                    s_rgb = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
                    s_val = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)[:, :, None] * w
                    acc += s_rgb * s_val
                    wsum += s_val
            rgb = np.where(valid[:, :, None] > 0.5, acc / np.maximum(wsum, 1e-6), rgb)
        arr[:, :, :3] = np.clip(rgb, 0.0, 1.0)
        img.pixels[:] = arr.ravel().tolist()

        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.filepath_raw = str(out_path)
        img.file_format = "PNG"
        img.save()

        for nt, node in created:
            nt.nodes.remove(node)
        bpy.data.images.remove(img)
        for obj in bake_objs:
            obj.data.uv_layers.active = obj.data.uv_layers["UVMap"]
            obj.select_set(False)
        for l_obj in lights:
            bpy.data.objects.remove(l_obj, do_unlink=True)
        return time.perf_counter() - t0

    day_sec = _run_bake("day", day_out)
    night_sec = _run_bake("night", night_out)
    return day_sec, night_sec


def merge_static_by_material(room_name: str, objs: list[bpy.types.Object]) -> list[bpy.types.Object]:
    """Join static baked meshes sharing the same material inside one room to cut draw calls."""
    by_mat: dict[str, list[bpy.types.Object]] = {}
    keep: list[bpy.types.Object] = []
    for obj in objs:
        if (
            obj.type != "MESH"
            or not obj.get("bake_lightmap", False)
            or obj.parent is not None
            or obj.get("instance_group")
            or obj.get("no_merge", False)
        ):
            keep.append(obj)
            continue
        mat_name = obj.data.materials[0].name if obj.data.materials else "Default"
        by_mat.setdefault(mat_name, []).append(obj)

    for mat_name, group in by_mat.items():
        if len(group) == 1:
            keep.append(group[0])
            continue
        bpy.ops.object.select_all(action="DESELECT")
        for g in group:
            g.select_set(True)
        bpy.context.view_layer.objects.active = group[0]
        bpy.ops.object.join()
        merged = bpy.context.active_object
        merged.name = f"{room_name}_Static_{mat_name}"
        merged["room"] = room_name
        merged["bake_lightmap"] = True
        keep.append(merged)

    bpy.ops.object.select_all(action="DESELECT")
    return keep


def export_selected_glb(objs: list[bpy.types.Object], out_path: Path, draco: bool = True, img_fmt: str = "JPEG") -> int:
    """Export only specified objects (plus their parents/children) to GLB and return byte size."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objs:
        if obj.name in bpy.data.objects:
            obj.select_set(True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        use_selection=True,
        export_format="GLB",
        export_extras=True,
        export_image_format=img_fmt,
        export_image_quality=84,
        export_draco_mesh_compression_enable=draco,
        export_draco_mesh_compression_level=6,
    )
    bpy.ops.object.select_all(action="DESELECT")
    return out_path.stat().st_size
