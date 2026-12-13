"""Build the Bedroom vertical slice in headless Blender 5.1 with Cycles day/night lightmaps.

Outputs (all gitignored):
- demo/frontend/public/assets/bedroom_slice.glb
- demo/frontend/public/assets/baked/lm_bedroom_day.png
- demo/frontend/public/assets/baked/lm_bedroom_night.png
- demo/frontend/public/assets/env/small_empty_room_3_1k.hdr
- demo/perf/bake_report.json (tracked perf metrics)
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Vector

DEMO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_SRC = DEMO_ROOT / "assets_src" / "polyhaven"
ASSETS_OUT = DEMO_ROOT / "frontend" / "public" / "assets"
BAKED_OUT = ASSETS_OUT / "baked"
ENV_OUT = ASSETS_OUT / "env"
PERF_OUT = DEMO_ROOT / "perf"

BAKE_RES = 512
BAKE_SAMPLES = 48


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
    """Assign deterministic cubic world-space UVs on UVMap (channel 0) for crisp tiled PBR."""
    if obj.type != "MESH":
        return
    mesh = obj.data
    if "UVMap" not in mesh.uv_layers:
        uv_layer = mesh.uv_layers.new(name="UVMap")
    else:
        uv_layer = mesh.uv_layers["UVMap"]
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


def load_image_cached(path: Path, colorspace: str = "sRGB") -> bpy.types.Image:
    for img in bpy.data.images:
        if Path(img.filepath) == path:
            return img
    img = bpy.data.images.load(str(path))
    img.colorspace_settings.name = colorspace
    return img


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
    transmission: float = 0.0,
    alpha: float = 1.0,
) -> bpy.types.Material:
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
    if transmission > 0.0 and "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if tex_dir is not None and col_file is not None:
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = "UVMap"

        tex_col = nt.nodes.new("ShaderNodeTexImage")
        tex_col.image = load_image_cached(tex_dir / col_file, "sRGB")
        nt.links.new(uv.outputs["UV"], tex_col.inputs["Vector"])
        nt.links.new(tex_col.outputs["Color"], bsdf.inputs["Base Color"])

        if nor_file is not None:
            tex_nor = nt.nodes.new("ShaderNodeTexImage")
            tex_nor.image = load_image_cached(tex_dir / nor_file, "Non-Color")
            nor_map = nt.nodes.new("ShaderNodeNormalMap")
            nor_map.inputs["Strength"].default_value = 0.55
            nt.links.new(uv.outputs["UV"], tex_nor.inputs["Vector"])
            nt.links.new(tex_nor.outputs["Color"], nor_map.inputs["Color"])
            nt.links.new(nor_map.outputs["Normal"], bsdf.inputs["Normal"])

        if arm_file is not None:
            tex_arm = nt.nodes.new("ShaderNodeTexImage")
            tex_arm.image = load_image_cached(tex_dir / arm_file, "Non-Color")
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
    bevel: float = 0.01,
    uv_scale: float = 0.5,
    bake: bool = True,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    if bevel > 0.0:
        set_smooth_with_bevel(obj, width=bevel, segments=2)
    bpy.context.view_layer.update()
    apply_box_uv(obj, scale=uv_scale)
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
    vertices: int = 24,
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
    obj["bake_lightmap"] = bake
    if parent is not None:
        obj.parent = parent
    return obj


def build_bedroom_geometry() -> dict[str, bpy.types.Object]:
    """Construct furnished architectural Bedroom 1 vertical slice (~5.8 x 5.0 x 3.0 m)."""
    floor_mat = make_pbr_material(
        "Mat_OakFloor",
        ASSETS_SRC / "laminate_floor_02",
        "laminate_floor_02_diff_1k.jpg",
        "laminate_floor_02_nor_gl_1k.jpg",
        "laminate_floor_02_arm_1k.jpg",
    )
    wall_mat = make_pbr_material(
        "Mat_PlasterWall",
        ASSETS_SRC / "plastered_wall_04",
        "plastered_wall_04_diff_1k.jpg",
        "plastered_wall_04_nor_gl_1k.jpg",
        "plastered_wall_04_arm_1k.jpg",
    )
    wood_mat = make_pbr_material(
        "Mat_WarmWood",
        ASSETS_SRC / "fine_grained_wood",
        "fine_grained_wood_col_1k.jpg",
        "fine_grained_wood_nor_gl_1k.jpg",
        "fine_grained_wood_arm_1k.jpg",
    )
    ceiling_mat = make_pbr_material("Mat_CeilingWhite", base_color=(0.91, 0.90, 0.88, 1.0), roughness=0.88)
    trim_mat = make_pbr_material("Mat_BaseboardWhite", base_color=(0.86, 0.85, 0.83, 1.0), roughness=0.55)
    linen_mat = make_pbr_material("Mat_BeddingLinen", base_color=(0.84, 0.82, 0.78, 1.0), roughness=0.90)
    duvet_mat = make_pbr_material("Mat_DuvetSage", base_color=(0.30, 0.42, 0.44, 1.0), roughness=0.88)
    rug_mat = make_pbr_material("Mat_RugCream", base_color=(0.68, 0.64, 0.58, 1.0), roughness=0.95)
    curtain_mat = make_pbr_material("Mat_CurtainSand", base_color=(0.74, 0.70, 0.63, 1.0), roughness=0.86)
    brass_mat = make_pbr_material("Mat_BrushedBrass", base_color=(0.76, 0.61, 0.34, 1.0), roughness=0.30, metallic=0.90)
    steel_mat = make_pbr_material("Mat_BrushedSteel", base_color=(0.68, 0.70, 0.73, 1.0), roughness=0.35, metallic=0.85)
    ac_body_mat = make_pbr_material("Mat_ACShell", base_color=(0.90, 0.91, 0.92, 1.0), roughness=0.38)
    ac_vent_mat = make_pbr_material("Mat_ACVent", base_color=(0.12, 0.14, 0.16, 1.0), roughness=0.65)
    ac_led_mat = make_pbr_material(
        "Mat_AC_LED",
        base_color=(0.15, 0.85, 0.45, 1.0),
        roughness=0.2,
        emission_color=(0.20, 0.95, 0.50, 1.0),
        emission_strength=2.0,
    )
    lamp_shade_mat = make_pbr_material(
        "Mat_LampShade",
        base_color=(0.93, 0.88, 0.76, 1.0),
        roughness=0.72,
        emission_color=(1.0, 0.78, 0.46, 1.0),
        emission_strength=1.4,
    )
    lamp_bulb_mat = make_pbr_material(
        "Mat_LampBulb",
        base_color=(1.0, 0.88, 0.64, 1.0),
        roughness=0.15,
        emission_color=(1.0, 0.84, 0.52, 1.0),
        emission_strength=4.0,
    )
    glass_mat = make_pbr_material(
        "Mat_WindowGlass",
        base_color=(0.82, 0.90, 0.96, 1.0),
        roughness=0.05,
        alpha=0.22,
    )
    art_frame_mat = make_pbr_material("Mat_ArtCanvas", base_color=(0.23, 0.32, 0.38, 1.0), roughness=0.75)

    # Room bounds: X [-2.9, +2.9], Y [-2.5, +2.5], Z [0.0, 3.0]
    add_box("Bedroom_Floor", (0.0, 0.0, -0.04), (5.84, 5.04, 0.08), floor_mat, bevel=0.0, uv_scale=0.55)
    add_box("Bedroom_Ceiling", (0.0, 0.0, 3.04), (5.84, 5.04, 0.08), ceiling_mat, bevel=0.0, uv_scale=0.35)

    # North wall (+Y) & South wall (-Y)
    add_box("Bedroom_Wall_North", (0.0, 2.58, 1.5), (6.0, 0.16, 3.0), wall_mat, bevel=0.0, uv_scale=0.38)
    add_box("Bedroom_Wall_South", (0.0, -2.58, 1.5), (6.0, 0.16, 3.0), wall_mat, bevel=0.0, uv_scale=0.38)

    # West wall (-X) with doorway cutout at Y in [0.40, 1.30], Z [0.0, 2.12]
    add_box("Bedroom_Wall_West_S", (-2.98, -1.05, 1.5), (0.16, 2.90, 3.0), wall_mat, bevel=0.0, uv_scale=0.38)
    add_box("Bedroom_Wall_West_N", (-2.98, 1.90, 1.5), (0.16, 1.20, 3.0), wall_mat, bevel=0.0, uv_scale=0.38)
    add_box("Bedroom_Wall_West_Top", (-2.98, 0.85, 2.56), (0.16, 0.90, 0.88), wall_mat, bevel=0.0, uv_scale=0.38)

    # Door assembly
    add_box("Bedroom_Door_Frame_L", (-2.90, 0.38, 1.06), (0.18, 0.05, 2.12), trim_mat, bevel=0.006)
    add_box("Bedroom_Door_Frame_R", (-2.90, 1.32, 1.06), (0.18, 0.05, 2.12), trim_mat, bevel=0.006)
    add_box("Bedroom_Door_Frame_T", (-2.90, 0.85, 2.14), (0.18, 0.98, 0.06), trim_mat, bevel=0.006)
    add_box("Bedroom_Door_Leaf", (-2.93, 0.85, 1.05), (0.05, 0.88, 2.09), wood_mat, bevel=0.008)
    add_cylinder("Bedroom_Door_Handle", (-2.86, 0.49, 1.00), 0.015, 0.11, brass_mat, rotation=(0.0, math.radians(90), 0.0), bake=False)

    # East wall (+X) with sunny window bay Y in [-0.95, 0.95], Z in [0.85, 2.38]
    add_box("Bedroom_Wall_East_S", (2.98, -1.725, 1.5), (0.16, 1.55, 3.0), wall_mat, bevel=0.0, uv_scale=0.38)
    add_box("Bedroom_Wall_East_N", (2.98, 1.725, 1.5), (0.16, 1.55, 3.0), wall_mat, bevel=0.0, uv_scale=0.38)
    add_box("Bedroom_Wall_East_Bot", (2.98, 0.0, 0.425), (0.16, 1.90, 0.85), wall_mat, bevel=0.0, uv_scale=0.38)
    add_box("Bedroom_Wall_East_Top", (2.98, 0.0, 2.69), (0.16, 1.90, 0.62), wall_mat, bevel=0.0, uv_scale=0.38)
    # Window sill, mullions, glass (glass does not cast shadows so sunlight pours cleanly inside)
    add_box("Bedroom_Window_Sill", (2.86, 0.0, 0.84), (0.24, 2.02, 0.05), trim_mat, bevel=0.008)
    add_box("Bedroom_Window_Mullion_C", (2.96, 0.0, 1.615), (0.06, 0.05, 1.53), trim_mat, bevel=0.005)
    add_box("Bedroom_Window_Mullion_T", (2.96, 0.0, 2.37), (0.08, 1.92, 0.05), trim_mat, bevel=0.005)
    glass = add_box("Bedroom_Window_Glass", (2.98, 0.0, 1.615), (0.015, 1.88, 1.50), glass_mat, bevel=0.0, bake=False)
    glass.visible_shadow = False

    # Curtains + brass rod
    add_cylinder("Bedroom_Curtain_Rod", (2.78, 0.0, 2.52), 0.016, 2.45, brass_mat, rotation=(math.radians(90), 0.0, 0.0), bake=False)
    add_box("Bedroom_Curtain_L", (2.78, 1.02, 1.38), (0.11, 0.42, 2.26), curtain_mat, bevel=0.025)
    add_box("Bedroom_Curtain_R", (2.78, -1.02, 1.38), (0.11, 0.42, 2.26), curtain_mat, bevel=0.025)

    # Skirting baseboards
    add_box("Baseboard_N", (0.0, 2.49, 0.06), (5.80, 0.02, 0.12), trim_mat, bevel=0.004)
    add_box("Baseboard_S", (0.0, -2.49, 0.06), (5.80, 0.02, 0.12), trim_mat, bevel=0.004)
    add_box("Baseboard_E", (2.89, 0.0, 0.06), (0.02, 5.00, 0.12), trim_mat, bevel=0.004)

    # Rug & Double Bed (centered at X=0.25, Y=1.42)
    add_box("Bedroom_Rug", (0.25, 0.90, 0.008), (2.90, 2.40, 0.016), rug_mat, bevel=0.006)
    add_box("Bed_Frame", (0.25, 1.44, 0.16), (1.82, 2.12, 0.24), wood_mat, bevel=0.015)
    add_box("Bed_Headboard", (0.25, 2.45, 0.62), (1.90, 0.09, 1.08), wood_mat, bevel=0.02)
    add_box("Bed_Mattress", (0.25, 1.44, 0.36), (1.72, 2.02, 0.22), linen_mat, bevel=0.04)
    add_box("Bed_Duvet", (0.25, 1.22, 0.40), (1.76, 1.48, 0.18), duvet_mat, bevel=0.045)
    add_box("Bed_Pillow_L", (-0.18, 2.16, 0.51), (0.64, 0.42, 0.14), linen_mat, bevel=0.045)
    add_box("Bed_Pillow_R", (0.68, 2.16, 0.51), (0.64, 0.42, 0.14), linen_mat, bevel=0.045)

    # Left & Right Nightstands
    add_box("Nightstand_L", (-0.98, 2.18, 0.27), (0.48, 0.46, 0.54), wood_mat, bevel=0.014)
    add_box("Nightstand_R", (1.48, 2.18, 0.27), (0.48, 0.46, 0.54), wood_mat, bevel=0.014)

    # Bedside Emissive Table Lamp (on Nightstand_L, X=-0.98, Y=2.18, Z=0.54)
    lamp_root = bpy.data.objects.new("Bedroom_Lamp", None)
    bpy.context.collection.objects.link(lamp_root)
    lamp_root.location = (-0.98, 2.18, 0.54)
    add_cylinder("Bedroom_Lamp_Base", (0.0, 0.0, 0.02), 0.085, 0.04, brass_mat, bake=False, parent=lamp_root)
    add_cylinder("Bedroom_Lamp_Stem", (0.0, 0.0, 0.15), 0.016, 0.24, brass_mat, bake=False, parent=lamp_root)
    add_cylinder("Bedroom_Lamp_Bulb", (0.0, 0.0, 0.26), 0.036, 0.05, lamp_bulb_mat, bake=False, parent=lamp_root)
    bpy.ops.mesh.primitive_cone_add(vertices=28, radius1=0.16, radius2=0.10, depth=0.22, location=(0.0, 0.0, 0.28))
    shade = bpy.context.active_object
    shade.name = "Bedroom_Lamp_Shade"
    for p in shade.data.polygons:
        p.use_smooth = True
    shade.data.materials.append(lamp_shade_mat)
    apply_box_uv(shade, scale=1.0)
    shade["bake_lightmap"] = False
    shade.parent = lamp_root

    # Animated Ceiling Fan Rotor Pivot at (0.0, -0.15, 2.74)
    add_cylinder("Bedroom_Fan_Canopy", (0.0, -0.15, 2.97), 0.08, 0.05, steel_mat, bake=False)
    add_cylinder("Bedroom_Fan_Rod", (0.0, -0.15, 2.86), 0.016, 0.24, steel_mat, bake=False)
    fan_rotor = bpy.data.objects.new("Bedroom_Fan_Rotor", None)
    bpy.context.collection.objects.link(fan_rotor)
    fan_rotor.location = (0.0, -0.15, 2.74)
    add_cylinder("Bedroom_Fan_Hub", (0.0, 0.0, 0.0), 0.13, 0.09, steel_mat, bake=False, parent=fan_rotor)
    add_cylinder("Bedroom_Fan_Cap", (0.0, 0.0, -0.05), 0.085, 0.02, ceiling_mat, bake=False, parent=fan_rotor)
    for b_idx in range(5):
        ang = (2.0 * math.pi * b_idx) / 5.0
        bx = math.cos(ang) * 0.42
        by = math.sin(ang) * 0.42
        blade = add_box(
            f"Bedroom_Fan_Blade_{b_idx}",
            (bx, by, 0.0),
            (0.60, 0.14, 0.014),
            wood_mat,
            bevel=0.005,
            bake=False,
            parent=fan_rotor,
        )
        blade.rotation_euler = Euler((math.radians(8.0), 0.0, ang), "XYZ")

    # Wall-mounted AC unit (NW wall)
    add_box("Bedroom_AC_Body", (-1.85, 2.38, 2.40), (0.98, 0.24, 0.30), ac_body_mat, bevel=0.025, bake=False)
    add_box("Bedroom_AC_Vent", (-1.85, 2.27, 2.30), (0.86, 0.04, 0.06), ac_vent_mat, bevel=0.004, bake=False)
    add_box("Bedroom_AC_Louvre", (-1.85, 2.25, 2.28), (0.84, 0.02, 0.04), ac_body_mat, bevel=0.003, bake=False)
    add_box("Bedroom_AC_LED", (-1.45, 2.255, 2.38), (0.025, 0.01, 0.015), ac_led_mat, bevel=0.0, bake=False)

    # Wardrobe (South-West corner)
    add_box("Bedroom_Wardrobe", (-2.10, -2.06, 1.08), (1.35, 0.62, 2.16), wood_mat, bevel=0.016)
    add_box("Wardrobe_Trim_Gap", (-2.10, -1.745, 1.08), (0.015, 0.02, 2.08), trim_mat, bevel=0.0)
    add_cylinder("Wardrobe_Handle_L", (-2.16, -1.73, 1.10), 0.012, 0.18, brass_mat, bake=False)
    add_cylinder("Wardrobe_Handle_R", (-2.04, -1.73, 1.10), 0.012, 0.18, brass_mat, bake=False)

    # Study Desk + Stool + Framed Art (South-East area)
    add_box("Bedroom_Desk_Top", (1.65, -2.10, 0.74), (1.35, 0.62, 0.045), wood_mat, bevel=0.01)
    for lx, ly in ((1.04, -2.35), (2.26, -2.35), (1.04, -1.85), (2.26, -1.85)):
        add_box(f"Desk_Leg_{lx:.1f}_{ly:.1f}", (lx, ly, 0.36), (0.05, 0.05, 0.72), steel_mat, bevel=0.005)
    add_cylinder("Bedroom_Stool_Seat", (1.65, -1.48, 0.46), 0.21, 0.05, duvet_mat, bake=True)
    add_cylinder("Bedroom_Stool_Stem", (1.65, -1.48, 0.23), 0.03, 0.44, steel_mat, bake=False)
    add_cylinder("Bedroom_Stool_Base", (1.65, -1.48, 0.02), 0.22, 0.03, steel_mat, bake=False)

    # Framed geometric artwork on South wall above desk
    add_box("Bedroom_WallArt_Frame", (1.65, -2.48, 1.56), (0.76, 0.035, 0.54), wood_mat, bevel=0.008)
    add_box("Bedroom_WallArt_Canvas", (1.65, -2.46, 1.56), (0.68, 0.015, 0.46), art_frame_mat, bevel=0.002)

    return {"lamp_root": lamp_root, "fan_rotor": fan_rotor}


def apply_modifiers_and_pack_lightmap_uv(bake_objs: list[bpy.types.Object]) -> None:
    """Apply Bevel modifiers cleanly and pack unified LightMap UV1 across static meshes."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bake_objs:
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        for mod in list(obj.modifiers):
            bpy.ops.object.modifier_apply(modifier=mod.name)
        obj.select_set(False)

    for obj in bake_objs:
        if "LightMap" not in obj.data.uv_layers:
            lm_uv = obj.data.uv_layers.new(name="LightMap")
        else:
            lm_uv = obj.data.uv_layers["LightMap"]
        obj.data.uv_layers.active = lm_uv
        obj.select_set(True)

    bpy.context.view_layer.objects.active = bake_objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Restore UVMap as render/active primary map before export
    for obj in bake_objs:
        obj.data.uv_layers.active = obj.data.uv_layers["UVMap"]
        obj.select_set(False)


def setup_world_and_lights(mode: str, hdri_path: Path) -> list[bpy.types.Object]:
    """Configure Day or Night Cycles world + lights without keeping lights in exported GLB."""
    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    world = scene.world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    temp_lights: list[bpy.types.Object] = []
    if mode == "day":
        env_tex = nt.nodes.new("ShaderNodeTexEnvironment")
        env_tex.image = load_image_cached(hdri_path, "Linear Rec.709")
        nt.links.new(env_tex.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.85

        sun_data = bpy.data.lights.new("Day_Sun", type="SUN")
        sun_data.energy = 2.4
        sun_data.color = (1.0, 0.96, 0.90)
        sun_data.angle = math.radians(4.5)
        sun_obj = bpy.data.objects.new("Day_Sun", sun_data)
        bpy.context.collection.objects.link(sun_obj)
        sun_obj.rotation_euler = Euler((math.radians(52.0), math.radians(15.0), math.radians(-105.0)), "XYZ")
        temp_lights.append(sun_obj)

        win_data = bpy.data.lights.new("Day_WindowFill", type="AREA")
        win_data.shape = "RECTANGLE"
        win_data.size = 1.7
        win_data.size_y = 1.3
        win_data.energy = 42.0
        win_data.color = (0.86, 0.93, 1.0)
        win_obj = bpy.data.objects.new("Day_WindowFill", win_data)
        bpy.context.collection.objects.link(win_obj)
        win_obj.location = (2.82, 0.0, 1.60)
        win_obj.rotation_euler = Euler((0.0, math.radians(-90.0), 0.0), "XYZ")
        temp_lights.append(win_obj)

        amb_data = bpy.data.lights.new("Day_CeilingBounce", type="AREA")
        amb_data.size = 3.2
        amb_data.energy = 24.0
        amb_data.color = (0.98, 0.97, 0.95)
        amb_obj = bpy.data.objects.new("Day_CeilingBounce", amb_data)
        bpy.context.collection.objects.link(amb_obj)
        amb_obj.location = (0.0, 0.0, 2.85)
        temp_lights.append(amb_obj)
    else:
        bg.inputs["Color"].default_value = (0.03, 0.05, 0.11, 1.0)
        bg.inputs["Strength"].default_value = 0.25

        moon_data = bpy.data.lights.new("Night_Moon", type="AREA")
        moon_data.shape = "RECTANGLE"
        moon_data.size = 1.7
        moon_data.size_y = 1.3
        moon_data.energy = 7.5
        moon_data.color = (0.55, 0.72, 1.0)
        moon_obj = bpy.data.objects.new("Night_Moon", moon_data)
        bpy.context.collection.objects.link(moon_obj)
        moon_obj.location = (2.82, 0.0, 1.60)
        moon_obj.rotation_euler = Euler((0.0, math.radians(-90.0), 0.0), "XYZ")
        temp_lights.append(moon_obj)

        lamp_data = bpy.data.lights.new("Night_BedsideLamp", type="POINT")
        lamp_data.energy = 42.0
        lamp_data.shadow_soft_size = 0.16
        lamp_data.color = (1.0, 0.76, 0.45)
        lamp_obj = bpy.data.objects.new("Night_BedsideLamp", lamp_data)
        bpy.context.collection.objects.link(lamp_obj)
        lamp_obj.location = (-0.98, 2.18, 0.92)
        temp_lights.append(lamp_obj)

        fill_data = bpy.data.lights.new("Night_SoftFill", type="AREA")
        fill_data.size = 3.5
        fill_data.energy = 8.0
        fill_data.color = (0.35, 0.45, 0.68)
        fill_obj = bpy.data.objects.new("Night_SoftFill", fill_data)
        bpy.context.collection.objects.link(fill_obj)
        fill_obj.location = (0.0, 0.0, 2.80)
        temp_lights.append(fill_obj)

    return temp_lights


def bake_irradiance_map(bake_objs: list[bpy.types.Object], out_path: Path, name: str) -> float:
    """Run Cycles DIFFUSE DIRECT+INDIRECT irradiance bake with OpenImageDenoise."""
    t0 = time.perf_counter()
    img = bpy.data.images.new(name=name, width=BAKE_RES, height=BAKE_RES, alpha=False, float_buffer=False)

    created_nodes: list[tuple[bpy.types.NodeTree, bpy.types.Node]] = []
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
            created_nodes.append((nt, node))
            created_nodes.append((nt, uv_node))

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

    # Apply fast edge-aware 3x3 smoothing over baked texels (skip black background gutters)
    arr = np.array(img.pixels[:], dtype=np.float32).reshape((BAKE_RES, BAKE_RES, 4))
    rgb = arr[:, :, :3].copy()
    valid = (rgb.max(axis=2) > 0.002).astype(np.float32)
    for _ in range(3):
        acc = np.zeros_like(rgb)
        wsum = np.zeros((BAKE_RES, BAKE_RES, 1), dtype=np.float32)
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

    for nt, node in created_nodes:
        nt.nodes.remove(node)
    for obj in bake_objs:
        obj.data.uv_layers.active = obj.data.uv_layers["UVMap"]
        obj.select_set(False)

    return time.perf_counter() - t0


def main() -> None:
    clear_scene()
    ASSETS_OUT.mkdir(parents=True, exist_ok=True)
    BAKED_OUT.mkdir(parents=True, exist_ok=True)
    ENV_OUT.mkdir(parents=True, exist_ok=True)
    PERF_OUT.mkdir(parents=True, exist_ok=True)

    hdri_src = ASSETS_SRC / "small_empty_room_3" / "small_empty_room_3_1k.hdr"
    hdri_dst = ENV_OUT / "small_empty_room_3_1k.hdr"
    if not hdri_dst.exists():
        shutil.copy2(hdri_src, hdri_dst)

    build_bedroom_geometry()
    bake_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.get("bake_lightmap", False)]
    apply_modifiers_and_pack_lightmap_uv(bake_objs)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = BAKE_SAMPLES
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.sample_clamp_direct = 4.0
    scene.cycles.sample_clamp_indirect = 2.0
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2

    # Bake Day & Night irradiance maps cleanly
    day_lights = setup_world_and_lights("day", hdri_src)
    day_sec = bake_irradiance_map(bake_objs, BAKED_OUT / "lm_bedroom_day.png", "LM_Bedroom_Day")
    for obj in day_lights:
        bpy.data.objects.remove(obj, do_unlink=True)

    night_lights = setup_world_and_lights("night", hdri_src)
    night_sec = bake_irradiance_map(bake_objs, BAKED_OUT / "lm_bedroom_night.png", "LM_Bedroom_Night")
    for obj in night_lights:
        bpy.data.objects.remove(obj, do_unlink=True)

    # Export uncompressed comparison GLB & Draco-compressed GLB
    raw_glb = ASSETS_OUT / "_tmp_bedroom_raw.glb"
    draco_glb = ASSETS_OUT / "bedroom_slice.glb"
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=str(raw_glb),
        export_format="GLB",
        export_image_format="AUTO",
        export_draco_mesh_compression_enable=False,
    )
    raw_bytes = raw_glb.stat().st_size
    raw_glb.unlink()

    bpy.ops.export_scene.gltf(
        filepath=str(draco_glb),
        export_format="GLB",
        export_image_format="AUTO",
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,
    )
    draco_bytes = draco_glb.stat().st_size

    tri_count = sum(len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH")
    report = {
        "scene": "bedroom_vertical_slice",
        "blender_version": bpy.app.version_string,
        "cycles_device": "CPU (13th Gen Intel Core i5-1335U)",
        "bake_resolution": BAKE_RES,
        "bake_samples": BAKE_SAMPLES,
        "denoiser": "OPENIMAGEDENOISE",
        "day_bake_seconds": round(day_sec, 2),
        "night_bake_seconds": round(night_sec, 2),
        "total_bake_seconds": round(day_sec + night_sec, 2),
        "triangle_estimate": tri_count,
        "compression": {
            "blender_draco_enabled": True,
            "external_ktx2_toktx": False,
            "external_meshopt_gltfpack": False,
            "uncompressed_glb_bytes": raw_bytes,
            "draco_glb_bytes": draco_bytes,
            "avatar_glb_bytes": (ASSETS_OUT / "avatar.glb").stat().st_size if (ASSETS_OUT / "avatar.glb").exists() else 0,
            "lm_day_bytes": (BAKED_OUT / "lm_bedroom_day.png").stat().st_size,
            "lm_night_bytes": (BAKED_OUT / "lm_bedroom_night.png").stat().st_size,
        },
    }
    (PERF_OUT / "bake_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("BEDROOM_BAKE_REPORT:", json.dumps(report))


if __name__ == "__main__":
    main()
