"""Build Bedroom 1 + Living Room + Shared Exterior in headless Blender 5.1.

Applies Step 3b scaling plan:
- Fixed Bedroom visual issues (pleated curtains, exterior garden backdrop, wood UV scale/gain, AC night bake).
- Repeated furniture (dining chairs, downlights) tagged for Three.js InstancedMesh.
- Static non-animated meshes merged per material inside each room after UV1 lightmap bake.
- Separate modular GLBs (bedroom_1.glb, living_room.glb, shared_exterior.glb) with 512px textures.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import bpy
from mathutils import Euler

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_utils import (
    BAKE_RES,
    BAKE_SAMPLES,
    TEX_MAX_SIZE,
    add_box,
    add_ceiling_fan,
    add_cylinder,
    add_pleated_curtain,
    apply_box_uv,
    clear_scene,
    export_selected_glb,
    load_image_scaled,
    make_pbr_material,
    merge_static_by_material,
    pack_lightmap_and_bake,
    set_smooth_with_bevel,
)

DEMO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_SRC = DEMO_ROOT / "assets_src" / "polyhaven"
ASSETS_OUT = DEMO_ROOT / "frontend" / "public" / "assets"
BAKED_OUT = ASSETS_OUT / "baked"
ENV_OUT = ASSETS_OUT / "env"
PERF_OUT = DEMO_ROOT / "perf"


def _setup_mats() -> dict[str, bpy.types.Material]:
    return {
        "floor": make_pbr_material(
            "Mat_OakFloor",
            ASSETS_SRC / "laminate_floor_02",
            "laminate_floor_02_diff_1k.jpg",
            "laminate_floor_02_nor_gl_1k.jpg",
            "laminate_floor_02_arm_1k.jpg",
        ),
        "wall": make_pbr_material(
            "Mat_PlasterWall",
            ASSETS_SRC / "plastered_wall_04",
            "plastered_wall_04_diff_1k.jpg",
            "plastered_wall_04_nor_gl_1k.jpg",
            "plastered_wall_04_arm_1k.jpg",
        ),
        "wood": make_pbr_material(
            "Mat_WarmWood",
            ASSETS_SRC / "fine_grained_wood",
            "fine_grained_wood_col_1k.jpg",
            "fine_grained_wood_nor_gl_1k.jpg",
            "fine_grained_wood_arm_1k.jpg",
            brightness_gain=1.45,
        ),
        "ceiling": make_pbr_material("Mat_CeilingWhite", base_color=(0.91, 0.90, 0.88, 1.0), roughness=0.88),
        "trim": make_pbr_material("Mat_BaseboardWhite", base_color=(0.86, 0.85, 0.83, 1.0), roughness=0.55),
        "linen": make_pbr_material("Mat_BeddingLinen", base_color=(0.85, 0.83, 0.79, 1.0), roughness=0.90),
        "duvet": make_pbr_material("Mat_DuvetSage", base_color=(0.31, 0.44, 0.46, 1.0), roughness=0.88),
        "sofa": make_pbr_material("Mat_SofaCharcoal", base_color=(0.24, 0.27, 0.32, 1.0), roughness=0.90),
        "pillow_accent": make_pbr_material("Mat_AccentOchre", base_color=(0.66, 0.50, 0.30, 1.0), roughness=0.88),
        "rug_bed": make_pbr_material("Mat_RugCream", base_color=(0.69, 0.65, 0.59, 1.0), roughness=0.95),
        "rug_living": make_pbr_material("Mat_RugLiving", base_color=(0.56, 0.53, 0.48, 1.0), roughness=0.94),
        "curtain": make_pbr_material("Mat_CurtainSand", base_color=(0.76, 0.71, 0.63, 1.0), roughness=0.86),
        "brass": make_pbr_material("Mat_BrushedBrass", base_color=(0.76, 0.61, 0.34, 1.0), roughness=0.30, metallic=0.90),
        "steel": make_pbr_material("Mat_BrushedSteel", base_color=(0.68, 0.70, 0.73, 1.0), roughness=0.35, metallic=0.85),
        "ac_body": make_pbr_material("Mat_ACShell", base_color=(0.88, 0.89, 0.91, 1.0), roughness=0.40),
        "ac_vent": make_pbr_material("Mat_ACVent", base_color=(0.12, 0.14, 0.16, 1.0), roughness=0.65),
        "ac_led": make_pbr_material(
            "Mat_AC_LED",
            base_color=(0.15, 0.85, 0.45, 1.0),
            roughness=0.2,
            emission_color=(0.20, 0.95, 0.50, 1.0),
            emission_strength=1.6,
        ),
        "lamp_shade": make_pbr_material(
            "Mat_LampShade",
            base_color=(0.93, 0.88, 0.76, 1.0),
            roughness=0.72,
            emission_color=(1.0, 0.78, 0.46, 1.0),
            emission_strength=1.2,
        ),
        "lamp_bulb": make_pbr_material(
            "Mat_LampBulb",
            base_color=(1.0, 0.88, 0.64, 1.0),
            roughness=0.15,
            emission_color=(1.0, 0.84, 0.52, 1.0),
            emission_strength=3.6,
        ),
        "tv_frame": make_pbr_material("Mat_TVFrame", base_color=(0.06, 0.06, 0.08, 1.0), roughness=0.35, metallic=0.4),
        "tv_screen": make_pbr_material(
            "Mat_TVScreen",
            base_color=(0.05, 0.08, 0.12, 1.0),
            roughness=0.12,
            emission_color=(0.22, 0.46, 0.76, 1.0),
            emission_strength=0.0,
        ),
        "glass": make_pbr_material("Mat_WindowGlass", base_color=(0.82, 0.90, 0.96, 1.0), roughness=0.05, alpha=0.18),
        "art_bed": make_pbr_material("Mat_ArtCanvas", base_color=(0.23, 0.34, 0.40, 1.0), roughness=0.75),
        "art_living": make_pbr_material("Mat_ArtTerracotta", base_color=(0.56, 0.34, 0.26, 1.0), roughness=0.78),
        "patio": make_pbr_material("Mat_PatioStone", base_color=(0.62, 0.60, 0.57, 1.0), roughness=0.88),
        "hedge": make_pbr_material("Mat_GardenFoliage", base_color=(0.19, 0.34, 0.18, 1.0), roughness=0.90),
        "fence": make_pbr_material("Mat_GardenWall", base_color=(0.76, 0.74, 0.70, 1.0), roughness=0.86),
    }


def build_shared_exterior(mats: dict[str, bpy.types.Material]) -> list[bpy.types.Object]:
    """Build sunlit exterior stone courtyard, garden hedges, and perimeter privacy walls."""
    r = "exterior"
    objs: list[bpy.types.Object] = []
    # Terrace slab outside East Bedroom (+X) and South Living Room (-Y)
    objs.append(add_box("Ext_Patio_East", (4.80, -0.50, -0.06), (3.80, 9.0, 0.08), mats["patio"], room=r, bevel=0.0, bake=False))
    objs.append(add_box("Ext_Patio_South", (-4.80, -5.00, -0.06), (11.5, 4.20, 0.08), mats["patio"], room=r, bevel=0.0, bake=False))
    # Garden raised planters + hedges visible directly outside windows
    objs.append(add_box("Ext_Planter_E", (5.30, 0.55, 0.22), (0.75, 4.60, 0.44), mats["fence"], room=r, bevel=0.02, bake=False))
    objs.append(add_box("Ext_Hedge_E", (5.30, 0.55, 0.85), (0.65, 4.40, 0.90), mats["hedge"], room=r, bevel=0.08, bake=False))
    objs.append(add_box("Ext_Wall_E", (6.25, 0.20, 1.25), (0.20, 8.60, 2.50), mats["fence"], room=r, bevel=0.0, bake=False))

    objs.append(add_box("Ext_Planter_S", (-6.20, -5.50, 0.22), (5.60, 0.75, 0.44), mats["fence"], room=r, bevel=0.02, bake=False))
    objs.append(add_box("Ext_Hedge_S", (-6.20, -5.50, 0.85), (5.40, 0.65, 0.90), mats["hedge"], room=r, bevel=0.08, bake=False))
    objs.append(add_box("Ext_Wall_S", (-5.50, -6.50, 1.25), (10.5, 0.20, 2.50), mats["fence"], room=r, bevel=0.0, bake=False))
    return objs


def _make_chair_template(mats: dict[str, bpy.types.Material], room: str) -> bpy.types.Mesh:
    """Create a single clean sculpted dining chair mesh for GPU instancing."""
    parts = [
        add_box("_chair_seat", (0.0, 0.0, 0.45), (0.44, 0.44, 0.05), mats["wood"], room=room, bevel=0.01, uv_scale=1.35, bake=False),
        add_box("_chair_back", (0.0, 0.20, 0.72), (0.44, 0.045, 0.50), mats["wood"], room=room, bevel=0.01, uv_scale=1.35, bake=False),
    ]
    for lx, ly in ((-0.18, -0.18), (0.18, -0.18), (-0.18, 0.18), (0.18, 0.18)):
        parts.append(add_box(f"_chair_leg_{lx}_{ly}", (lx, ly, 0.22), (0.04, 0.04, 0.44), mats["wood"], room=room, bevel=0.005, uv_scale=1.35, bake=False))
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        bpy.context.view_layer.objects.active = p
        p.select_set(True)
        for mod in list(p.modifiers):
            bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    tpl = bpy.context.active_object
    mesh = tpl.data
    bpy.data.objects.remove(tpl, do_unlink=True)
    return mesh


def _place_instanced(name: str, mesh: bpy.types.Mesh, loc: tuple[float, float, float], rot_z: float, group: str, room: str) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = loc
    obj.rotation_euler = Euler((0.0, 0.0, rot_z), "XYZ")
    obj["room"] = room
    obj["instance_group"] = group
    obj["bake_lightmap"] = False
    return obj


def build_bedroom_1(mats: dict[str, bpy.types.Material], downlight_mesh: bpy.types.Mesh) -> None:
    """Author Bedroom 1 (X [-2.82, 2.98], Y [-2.50, 2.50]) with visual fixes."""
    r = "bedroom_1"
    # Floor & Ceiling
    add_box("Bed_Floor", (0.08, 0.0, -0.04), (5.80, 5.00, 0.08), mats["floor"], room=r, bevel=0.0, uv_scale=0.58)
    add_box("Bed_Threshold", (-2.90, 0.85, -0.04), (0.18, 1.02, 0.08), mats["floor"], room=r, bevel=0.0, uv_scale=0.58)
    add_box("Bed_Ceiling", (0.08, 0.0, 3.04), (5.80, 5.00, 0.08), mats["ceiling"], room=r, bevel=0.0, uv_scale=0.35)

    # North & South walls
    add_box("Bed_Wall_N", (0.08, 2.58, 1.5), (6.00, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed_Wall_S", (0.08, -2.58, 1.5), (6.00, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)

    # West partition wall (shared face at X=-2.90, open doorway Y [0.35, 1.35], Z [0, 2.12])
    add_box("Bed_Wall_W_S", (-2.90, -1.075, 1.5), (0.16, 2.85, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed_Wall_W_N", (-2.90, 1.925, 1.5), (0.16, 1.15, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed_Wall_W_Top", (-2.90, 0.85, 2.56), (0.16, 1.00, 0.88), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)

    # Door trim + swung-open Door leaf (tucked North-West inside Bedroom at Y in [1.35, 2.25])
    add_box("Bed_Door_Frame_L", (-2.90, 0.33, 1.06), (0.19, 0.05, 2.12), mats["trim"], room=r, bevel=0.005)
    add_box("Bed_Door_Frame_R", (-2.90, 1.37, 1.06), (0.19, 0.05, 2.12), mats["trim"], room=r, bevel=0.005)
    add_box("Bed_Door_Frame_T", (-2.90, 0.85, 2.14), (0.19, 1.09, 0.06), mats["trim"], room=r, bevel=0.005)
    door = add_box("Bedroom_Door_Leaf", (-2.42, 1.46, 1.05), (0.94, 0.045, 2.09), mats["wood"], room=r, bevel=0.008, uv_scale=1.35, rotation=(0.0, 0.0, math.radians(-12.0)))
    door["no_merge"] = True

    # East wall with sunlit window shifted slightly North (Y [-0.30, 1.50]) so curtains stay left of HUD
    add_box("Bed_Wall_E_S", (3.06, -1.40, 1.5), (0.16, 2.20, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed_Wall_E_N", (3.06, 2.00, 1.5), (0.16, 1.00, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed_Wall_E_Bot", (3.06, 0.60, 0.425), (0.16, 1.80, 0.85), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed_Wall_E_Top", (3.06, 0.60, 2.69), (0.16, 1.80, 0.62), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed_Win_Sill", (2.94, 0.60, 0.84), (0.24, 1.92, 0.05), mats["trim"], room=r, bevel=0.008)
    add_box("Bed_Win_Mullion_C", (3.04, 0.60, 1.615), (0.06, 0.05, 1.53), mats["trim"], room=r, bevel=0.005)
    add_box("Bed_Win_Mullion_T", (3.04, 0.60, 2.37), (0.08, 1.82, 0.05), mats["trim"], room=r, bevel=0.005)
    glass = add_box("Bed_Win_Glass", (3.06, 0.60, 1.615), (0.015, 1.78, 1.50), mats["glass"], room=r, bevel=0.0, bake=False)
    glass.visible_shadow = False

    # Pleated East Curtains + brass rod
    add_cylinder("Bed_Curtain_Rod", (2.86, 0.60, 2.52), 0.016, 2.38, mats["brass"], room=r, rotation=(math.radians(90), 0.0, 0.0), bake=False)
    c_l = add_pleated_curtain("Bedroom_Curtain_L", (2.86, 1.62, 1.38), 0.44, 2.26, 0.09, mats["curtain"], room=r, axis="Y", pleats=6, bake=True)
    c_l["no_merge"] = True
    c_r = add_pleated_curtain("Bedroom_Curtain_R", (2.86, -0.42, 1.38), 0.44, 2.26, 0.09, mats["curtain"], room=r, axis="Y", pleats=6, bake=True)
    c_r["no_merge"] = True

    # Baseboards
    add_box("Bed_Base_N", (0.08, 2.49, 0.06), (5.80, 0.02, 0.12), mats["trim"], room=r, bevel=0.004)
    add_box("Bed_Base_S", (0.08, -2.49, 0.06), (5.80, 0.02, 0.12), mats["trim"], room=r, bevel=0.004)
    add_box("Bed_Base_E", (2.97, 0.0, 0.06), (0.02, 5.00, 0.12), mats["trim"], room=r, bevel=0.004)

    # Double Bed + Bedding + Rug (improved wood UV scale 1.35 + brighter oak gain)
    add_box("Bedroom_Rug", (0.25, 0.90, 0.008), (2.90, 2.40, 0.016), mats["rug_bed"], room=r, bevel=0.006)
    add_box("Bed_Frame", (0.25, 1.44, 0.16), (1.82, 2.12, 0.24), mats["wood"], room=r, bevel=0.015, uv_scale=1.35)
    add_box("Bed_Headboard", (0.25, 2.45, 0.62), (1.90, 0.09, 1.08), mats["wood"], room=r, bevel=0.02, uv_scale=1.35)
    add_box("Bed_Mattress", (0.25, 1.44, 0.36), (1.72, 2.02, 0.22), mats["linen"], room=r, bevel=0.04)
    add_box("Bed_Duvet", (0.25, 1.22, 0.40), (1.76, 1.48, 0.18), mats["duvet"], room=r, bevel=0.045)
    add_box("Bed_Pillow_L", (-0.18, 2.16, 0.51), (0.64, 0.42, 0.14), mats["linen"], room=r, bevel=0.045)
    add_box("Bed_Pillow_R", (0.68, 2.16, 0.51), (0.64, 0.42, 0.14), mats["linen"], room=r, bevel=0.045)

    # Nightstands & Bedside Emissive Lamp
    add_box("Nightstand_L", (-0.98, 2.18, 0.27), (0.48, 0.46, 0.54), mats["wood"], room=r, bevel=0.014, uv_scale=1.35)
    add_box("Nightstand_R", (1.48, 2.18, 0.27), (0.48, 0.46, 0.54), mats["wood"], room=r, bevel=0.014, uv_scale=1.35)

    lamp_root = bpy.data.objects.new("Bedroom_Lamp", None)
    bpy.context.collection.objects.link(lamp_root)
    lamp_root.location = (-0.98, 2.18, 0.54)
    lamp_root["room"] = r
    add_cylinder("Bedroom_Lamp_Base", (0.0, 0.0, 0.02), 0.085, 0.04, mats["brass"], room=r, bake=False, parent=lamp_root)
    add_cylinder("Bedroom_Lamp_Stem", (0.0, 0.0, 0.15), 0.016, 0.24, mats["brass"], room=r, bake=False, parent=lamp_root)
    add_cylinder("Bedroom_Lamp_Bulb", (0.0, 0.0, 0.26), 0.036, 0.05, mats["lamp_bulb"], room=r, bake=False, parent=lamp_root)
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.16, radius2=0.10, depth=0.22, location=(0.0, 0.0, 0.28))
    shade = bpy.context.active_object
    shade.name = "Bedroom_Lamp_Shade"
    for p in shade.data.polygons:
        p.use_smooth = True
    shade.data.materials.append(mats["lamp_shade"])
    apply_box_uv(shade, scale=1.0)
    shade["room"] = r
    shade["bake_lightmap"] = False
    shade.parent = lamp_root

    # Ceiling Fan (slightly lower Z=2.62 drop so blades appear cleanly in bedroom overview)
    add_ceiling_fan("Bedroom_Fan", (0.05, -0.10, 3.00), r, mats["steel"], mats["wood"], mats["ceiling"], drop_z=2.62)

    # AC Unit: AC_Body baked in lightmap so it dims naturally at night; Louvre kept unmerged for animation
    add_box("Bedroom_AC_Body", (-1.75, 2.38, 2.40), (0.98, 0.24, 0.30), mats["ac_body"], room=r, bevel=0.025, bake=True)
    add_box("Bedroom_AC_Vent", (-1.75, 2.27, 2.30), (0.86, 0.04, 0.06), mats["ac_vent"], room=r, bevel=0.004, bake=True)
    louvre = add_box("Bedroom_AC_Louvre", (-1.75, 2.25, 2.28), (0.84, 0.02, 0.04), mats["ac_body"], room=r, bevel=0.003, bake=True)
    louvre["no_merge"] = True
    add_box("Bedroom_AC_LED", (-1.35, 2.255, 2.38), (0.025, 0.01, 0.015), mats["ac_led"], room=r, bevel=0.0, bake=False)

    # Wardrobe (SW corner) & Study Desk/Stool (SE corner)
    add_box("Bedroom_Wardrobe", (-2.12, -2.06, 1.08), (1.30, 0.62, 2.16), mats["wood"], room=r, bevel=0.016, uv_scale=1.35)
    add_box("Wardrobe_Gap", (-2.12, -1.745, 1.08), (0.015, 0.02, 2.08), mats["trim"], room=r, bevel=0.0)
    add_cylinder("Wardrobe_Handle_L", (-2.18, -1.73, 1.10), 0.012, 0.18, mats["brass"], room=r, bake=False)
    add_cylinder("Wardrobe_Handle_R", (-2.06, -1.73, 1.10), 0.012, 0.18, mats["brass"], room=r, bake=False)

    add_box("Bedroom_Desk_Top", (1.65, -2.10, 0.74), (1.35, 0.62, 0.045), mats["wood"], room=r, bevel=0.01, uv_scale=1.35)
    for lx, ly in ((1.04, -2.35), (2.26, -2.35), (1.04, -1.85), (2.26, -1.85)):
        add_box(f"Desk_Leg_{lx:.1f}_{ly:.1f}", (lx, ly, 0.36), (0.05, 0.05, 0.72), mats["steel"], room=r, bevel=0.005)
    add_cylinder("Bedroom_Stool_Seat", (1.65, -1.48, 0.46), 0.21, 0.05, mats["duvet"], room=r, bake=True)
    add_cylinder("Bedroom_Stool_Stem", (1.65, -1.48, 0.23), 0.03, 0.44, mats["steel"], room=r, bake=False)
    add_cylinder("Bedroom_Stool_Base", (1.65, -1.48, 0.02), 0.22, 0.03, mats["steel"], room=r, bake=False)
    add_box("Bedroom_WallArt_Frame", (1.65, -2.48, 1.56), (0.76, 0.035, 0.54), mats["wood"], room=r, bevel=0.008, uv_scale=1.35)
    add_box("Bedroom_WallArt_Canvas", (1.65, -2.46, 1.56), (0.68, 0.015, 0.46), mats["art_bed"], room=r, bevel=0.002)

    _place_instanced("Instanced_Downlight_Bed_0", downlight_mesh, (-1.65, -1.20, 2.99), 0.0, "downlight", r)
    _place_instanced("Instanced_Downlight_Bed_1", downlight_mesh, (1.75, 1.35, 2.99), 0.0, "downlight", r)


def build_living_room(mats: dict[str, bpy.types.Material], chair_mesh: bpy.types.Mesh, downlight_mesh: bpy.types.Mesh) -> None:
    """Author Living Room (X [-9.30, -2.98], Y [-3.00, 3.00]) connected to Bedroom 1."""
    r = "living_room"
    # Floor & Ceiling (6.32 x 6.00 m = 37.9 m2)
    add_box("Liv_Floor", (-6.14, 0.0, -0.04), (6.32, 6.00, 0.08), mats["floor"], room=r, bevel=0.0, uv_scale=0.58)
    add_box("Liv_Ceiling", (-6.14, 0.0, 3.04), (6.32, 6.00, 0.08), mats["ceiling"], room=r, bevel=0.0, uv_scale=0.35)

    # North & West solid walls
    add_box("Liv_Wall_N", (-6.14, 3.08, 1.5), (6.48, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Wall_W", (-9.38, 0.0, 1.5), (0.16, 6.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)

    # South wall with wide garden window (X in [-7.40, -4.80], Z in [0.70, 2.40])
    add_box("Liv_Wall_S_W", (-8.39, -3.08, 1.5), (1.98, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Wall_S_E", (-3.89, -3.08, 1.5), (1.82, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Wall_S_Bot", (-6.10, -3.08, 0.35), (2.60, 0.16, 0.70), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Wall_S_Top", (-6.10, -3.08, 2.70), (2.60, 0.16, 0.60), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Win_Sill", (-6.10, -2.96, 0.69), (2.72, 0.24, 0.05), mats["trim"], room=r, bevel=0.008)
    add_box("Liv_Win_Mullion_C", (-6.10, -3.06, 1.55), (0.05, 0.06, 1.70), mats["trim"], room=r, bevel=0.005)
    add_box("Liv_Win_Mullion_T", (-6.10, -3.06, 2.39), (2.62, 0.08, 0.05), mats["trim"], room=r, bevel=0.005)
    glass = add_box("Liv_Win_Glass", (-6.10, -3.08, 1.55), (2.56, 0.015, 1.66), mats["glass"], room=r, bevel=0.0, bake=False)
    glass.visible_shadow = False

    # Pleated South Curtains + rod
    add_cylinder("Liv_Curtain_Rod", (-6.10, -2.86, 2.54), 0.016, 3.30, mats["brass"], room=r, rotation=(0.0, math.radians(90), 0.0), bake=False)
    c_l = add_pleated_curtain("Living_Curtain_L", (-7.56, -2.86, 1.38), 0.56, 2.28, 0.09, mats["curtain"], room=r, axis="X", pleats=7, bake=True)
    c_l["no_merge"] = True
    c_r = add_pleated_curtain("Living_Curtain_R", (-4.64, -2.86, 1.38), 0.56, 2.28, 0.09, mats["curtain"], room=r, axis="X", pleats=7, bake=True)
    c_r["no_merge"] = True

    # Baseboards
    add_box("Liv_Base_N", (-6.14, 2.99, 0.06), (6.32, 0.02, 0.12), mats["trim"], room=r, bevel=0.004)
    add_box("Liv_Base_W", (-9.29, 0.0, 0.06), (0.02, 6.00, 0.12), mats["trim"], room=r, bevel=0.004)
    add_box("Liv_Base_S_W", (-8.35, -2.99, 0.06), (1.90, 0.02, 0.12), mats["trim"], room=r, bevel=0.004)
    add_box("Liv_Base_S_E", (-3.92, -2.99, 0.06), (1.88, 0.02, 0.12), mats["trim"], room=r, bevel=0.004)

    # Living Area Rug + 3-Seater Sofa + Coffee Table
    add_box("Living_Rug", (-6.25, 0.35, 0.008), (3.60, 2.75, 0.016), mats["rug_living"], room=r, bevel=0.006)
    add_box("Sofa_Base", (-6.25, -0.55, 0.22), (2.30, 0.88, 0.26), mats["sofa"], room=r, bevel=0.02)
    add_box("Sofa_Back", (-6.25, -0.92, 0.56), (2.30, 0.20, 0.62), mats["sofa"], room=r, bevel=0.03)
    add_box("Sofa_Arm_L", (-7.30, -0.55, 0.44), (0.20, 0.88, 0.42), mats["sofa"], room=r, bevel=0.025)
    add_box("Sofa_Arm_R", (-5.20, -0.55, 0.44), (0.20, 0.88, 0.42), mats["sofa"], room=r, bevel=0.025)
    for idx, cx in enumerate((-6.90, -6.25, -5.60)):
        add_box(f"Sofa_Cushion_{idx}", (cx, -0.49, 0.39), (0.62, 0.68, 0.14), mats["sofa"], room=r, bevel=0.035)
    add_box("Sofa_Pillow_L", (-7.02, -0.74, 0.62), (0.40, 0.14, 0.34), mats["pillow_accent"], room=r, bevel=0.035, rotation=(math.radians(-12), 0.0, 0.0))
    add_box("Sofa_Pillow_R", (-5.48, -0.74, 0.62), (0.40, 0.14, 0.34), mats["pillow_accent"], room=r, bevel=0.035, rotation=(math.radians(-12), 0.0, 0.0))

    # Coffee Table + Decor
    add_box("Coffee_Table_Top", (-6.25, 0.72, 0.42), (1.30, 0.70, 0.045), mats["wood"], room=r, bevel=0.012, uv_scale=1.35)
    for lx, ly in ((-6.82, 0.43), (-5.68, 0.43), (-6.82, 1.01), (-5.68, 1.01)):
        add_box(f"CT_Leg_{lx:.2f}_{ly:.2f}", (lx, ly, 0.20), (0.045, 0.045, 0.40), mats["steel"], room=r, bevel=0.005)
    add_box("Coffee_Book_1", (-6.15, 0.72, 0.46), (0.28, 0.22, 0.032), mats["linen"], room=r, bevel=0.004)
    add_box("Coffee_Book_2", (-6.12, 0.70, 0.49), (0.24, 0.18, 0.026), mats["duvet"], room=r, bevel=0.004)

    # TV Console & 65" Smart TV (North wall)
    add_box("TV_Console", (-6.25, 2.66, 0.26), (2.20, 0.48, 0.52), mats["wood"], room=r, bevel=0.014, uv_scale=1.35)
    add_box("Living_TV_Frame", (-6.25, 2.94, 1.24), (1.54, 0.05, 0.90), mats["tv_frame"], room=r, bevel=0.008, bake=False)
    tv_scr = add_box("Living_TV_Screen", (-6.25, 2.91, 1.24), (1.46, 0.015, 0.82), mats["tv_screen"], room=r, bevel=0.0, bake=False)
    tv_scr["no_merge"] = True

    # Living Room Standing Floor Lamp (West side of Sofa: X=-8.05, Y=-0.45)
    lamp_root = bpy.data.objects.new("Living_Lamp", None)
    bpy.context.collection.objects.link(lamp_root)
    lamp_root.location = (-8.05, -0.45, 0.0)
    lamp_root["room"] = r
    add_cylinder("Living_Lamp_Base", (0.0, 0.0, 0.02), 0.18, 0.04, mats["brass"], room=r, bake=False, parent=lamp_root)
    add_cylinder("Living_Lamp_Stem", (0.0, 0.0, 0.78), 0.020, 1.50, mats["brass"], room=r, bake=False, parent=lamp_root)
    add_cylinder("Living_Lamp_Bulb", (0.0, 0.0, 1.52), 0.045, 0.06, mats["lamp_bulb"], room=r, bake=False, parent=lamp_root)
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.22, radius2=0.14, depth=0.30, location=(0.0, 0.0, 1.54))
    l_shade = bpy.context.active_object
    l_shade.name = "Living_Lamp_Shade"
    for p in l_shade.data.polygons:
        p.use_smooth = True
    l_shade.data.materials.append(mats["lamp_shade"])
    apply_box_uv(l_shade, scale=1.0)
    l_shade["room"] = r
    l_shade["bake_lightmap"] = False
    l_shade.parent = lamp_root

    # Living Ceiling Fan & Wall AC
    add_ceiling_fan("Living_Fan", (-6.20, 0.25, 3.00), r, mats["steel"], mats["wood"], mats["ceiling"], drop_z=2.62)
    add_box("Living_AC_Body", (-8.35, 2.86, 2.40), (1.02, 0.24, 0.30), mats["ac_body"], room=r, bevel=0.025, bake=True)
    add_box("Living_AC_Vent", (-8.35, 2.75, 2.30), (0.88, 0.04, 0.06), mats["ac_vent"], room=r, bevel=0.004, bake=True)
    l_louvre = add_box("Living_AC_Louvre", (-8.35, 2.73, 2.28), (0.86, 0.02, 0.04), mats["ac_body"], room=r, bevel=0.003, bake=True)
    l_louvre["no_merge"] = True
    add_box("Living_AC_LED", (-7.93, 2.735, 2.38), (0.025, 0.01, 0.015), mats["ac_led"], room=r, bevel=0.0, bake=False)

    # Framed Art on West Wall
    add_box("Liv_WallArt_Frame", (-9.28, 0.25, 1.62), (0.035, 1.10, 0.72), mats["wood"], room=r, bevel=0.008, uv_scale=1.35)
    add_box("Liv_WallArt_Canvas", (-9.26, 0.25, 1.62), (0.015, 0.98, 0.62), mats["art_living"], room=r, bevel=0.002)

    # Dining / Reading Nook (South-East area of Living Room) with 4 Instanced Chairs!
    add_box("Dining_Table_Top", (-4.10, -1.70, 0.75), (1.28, 0.86, 0.045), mats["wood"], room=r, bevel=0.012, uv_scale=1.35)
    for lx, ly in ((-4.64, -2.04), (-3.56, -2.04), (-4.64, -1.36), (-3.56, -1.36)):
        add_box(f"Dining_Leg_{lx:.2f}_{ly:.2f}", (lx, ly, 0.365), (0.05, 0.05, 0.73), mats["steel"], room=r, bevel=0.005)
    chair_locs = [
        ((-4.10, -2.35, 0.0), 0.0),
        ((-4.10, -1.05, 0.0), math.pi),
        ((-4.95, -1.70, 0.0), -math.pi * 0.5),
        ((-3.25, -1.70, 0.0), math.pi * 0.5),
    ]
    for idx, (loc, rz) in enumerate(chair_locs):
        _place_instanced(f"Instanced_Chair_{idx}", chair_mesh, loc, rz, "chair", r)

    _place_instanced("Instanced_Downlight_Liv_0", downlight_mesh, (-8.10, -1.40, 2.99), 0.0, "downlight", r)
    _place_instanced("Instanced_Downlight_Liv_1", downlight_mesh, (-4.20, 1.65, 2.99), 0.0, "downlight", r)


def _setup_world_and_lights(mode: str, hdri_path: Path) -> list[bpy.types.Object]:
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

    temp: list[bpy.types.Object] = []
    if mode == "day":
        env_tex = nt.nodes.new("ShaderNodeTexEnvironment")
        env_tex.image = bpy.data.images.load(str(hdri_path), check_existing=True)
        env_tex.image.colorspace_settings.name = "Linear Rec.709"
        nt.links.new(env_tex.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.85

        sun = bpy.data.lights.new("Day_Sun", type="SUN")
        sun.energy = 2.3
        sun.color = (1.0, 0.96, 0.90)
        sun.angle = math.radians(4.5)
        s_obj = bpy.data.objects.new("Day_Sun", sun)
        bpy.context.collection.objects.link(s_obj)
        s_obj.rotation_euler = Euler((math.radians(52.0), math.radians(18.0), math.radians(-125.0)), "XYZ")
        temp.append(s_obj)

        for tag, loc, rot, sx, sy in (
            ("WinBed", (2.90, 0.60, 1.60), (0.0, math.radians(-90.0), 0.0), 1.6, 1.3),
            ("WinLiv", (-6.10, -2.92, 1.55), (math.radians(-90.0), 0.0, 0.0), 2.3, 1.4),
        ):
            w = bpy.data.lights.new(f"Day_{tag}", type="AREA")
            w.shape = "RECTANGLE"
            w.size = sx
            w.size_y = sy
            w.energy = 44.0
            w.color = (0.86, 0.93, 1.0)
            w_obj = bpy.data.objects.new(f"Day_{tag}", w)
            bpy.context.collection.objects.link(w_obj)
            w_obj.location = loc
            w_obj.rotation_euler = Euler(rot, "XYZ")
            temp.append(w_obj)

        for tag, loc in (("BounceBed", (0.1, 0.0, 2.85)), ("BounceLiv", (-6.1, 0.0, 2.85))):
            b = bpy.data.lights.new(f"Day_{tag}", type="AREA")
            b.size = 3.4
            b.energy = 24.0
            b.color = (0.98, 0.97, 0.95)
            b_obj = bpy.data.objects.new(f"Day_{tag}", b)
            bpy.context.collection.objects.link(b_obj)
            b_obj.location = loc
            temp.append(b_obj)
    else:
        bg.inputs["Color"].default_value = (0.03, 0.05, 0.11, 1.0)
        bg.inputs["Strength"].default_value = 0.25

        for tag, loc, rot in (
            ("MoonBed", (2.90, 0.60, 1.60), (0.0, math.radians(-90.0), 0.0)),
            ("MoonLiv", (-6.10, -2.92, 1.55), (math.radians(-90.0), 0.0, 0.0)),
        ):
            m = bpy.data.lights.new(f"Night_{tag}", type="AREA")
            m.size = 1.8
            m.energy = 7.5
            m.color = (0.55, 0.72, 1.0)
            m_obj = bpy.data.objects.new(f"Night_{tag}", m)
            bpy.context.collection.objects.link(m_obj)
            m_obj.location = loc
            m_obj.rotation_euler = Euler(rot, "XYZ")
            temp.append(m_obj)

        # Bedroom bedside lamp + Living room floor lamp localized pools
        for tag, loc, power in (
            ("LampBed", (-0.98, 2.18, 0.85), 34.0),
            ("LampLiv", (-8.05, -0.45, 1.56), 44.0),
        ):
            pt = bpy.data.lights.new(f"Night_{tag}", type="POINT")
            pt.energy = power
            pt.shadow_soft_size = 0.18
            pt.color = (1.0, 0.76, 0.45)
            p_obj = bpy.data.objects.new(f"Night_{tag}", pt)
            bpy.context.collection.objects.link(p_obj)
            p_obj.location = loc
            temp.append(p_obj)

        for tag, loc in (("FillBed", (0.1, 0.0, 2.80)), ("FillLiv", (-6.1, 0.0, 2.80))):
            f = bpy.data.lights.new(f"Night_{tag}", type="AREA")
            f.size = 3.5
            f.energy = 8.0
            f.color = (0.35, 0.45, 0.68)
            f_obj = bpy.data.objects.new(f"Night_{tag}", f)
            bpy.context.collection.objects.link(f_obj)
            f_obj.location = loc
            temp.append(f_obj)

    return temp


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

    mats = _setup_mats()
    chair_mesh = _make_chair_template(mats, "living_room")
    downlight_ring = add_cylinder("_dl_tpl", (0.0, 0.0, 0.0), 0.075, 0.02, mats["steel"], room="shared", vertices=16, bake=False)
    downlight_mesh = downlight_ring.data
    bpy.data.objects.remove(downlight_ring, do_unlink=True)

    build_shared_exterior(mats)
    build_bedroom_1(mats, downlight_mesh)
    build_living_room(mats, chair_mesh, downlight_mesh)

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

    def lights_cb(mode: str):
        return _setup_world_and_lights(mode, hdri_src)

    bed_objs = [o for o in bpy.data.objects if o.get("room") == "bedroom_1"]
    liv_objs = [o for o in bpy.data.objects if o.get("room") == "living_room"]
    ext_objs = [o for o in bpy.data.objects if o.get("room") == "exterior"]

    bed_day_s, bed_night_s = pack_lightmap_and_bake(
        bed_objs,
        BAKED_OUT / "lm_bedroom_day.png",
        BAKED_OUT / "lm_bedroom_night.png",
        lights_cb,
    )
    liv_day_s, liv_night_s = pack_lightmap_and_bake(
        liv_objs,
        BAKED_OUT / "lm_living_day.png",
        BAKED_OUT / "lm_living_night.png",
        lights_cb,
    )

    bed_final = merge_static_by_material("Bedroom1", bed_objs)
    liv_final = merge_static_by_material("LivingRoom", liv_objs)

    bed_glb_bytes = export_selected_glb(bed_final, ASSETS_OUT / "bedroom_1.glb", draco=True, img_fmt="JPEG")
    liv_glb_bytes = export_selected_glb(liv_final, ASSETS_OUT / "living_room.glb", draco=True, img_fmt="JPEG")
    ext_glb_bytes = export_selected_glb(ext_objs, ASSETS_OUT / "shared_exterior.glb", draco=True, img_fmt="JPEG")

    # Project 6-zone single-storey home (Bedroom1, Bedroom2, LivingRoom, Kitchen, Hallway, Bathroom)
    avatar_bytes = (ASSETS_OUT / "avatar.glb").stat().st_size if (ASSETS_OUT / "avatar.glb").exists() else 0
    two_room_total = bed_glb_bytes + liv_glb_bytes + ext_glb_bytes + avatar_bytes
    projected_whole_house_bytes = two_room_total + int(bed_glb_bytes * 3.5)

    report = {
        "step": "3b_two_rooms_bedroom_and_living",
        "blender_version": bpy.app.version_string,
        "cycles_device": "CPU (13th Gen Intel Core i5-1335U)",
        "texture_max_px": TEX_MAX_SIZE,
        "texture_format": "JPEG (quality 84; KTX2 toktx absent)",
        "bake_resolution": BAKE_RES,
        "bake_samples": BAKE_SAMPLES,
        "bake_seconds": {
            "bedroom_day": round(bed_day_s, 2),
            "bedroom_night": round(bed_night_s, 2),
            "living_day": round(liv_day_s, 2),
            "living_night": round(liv_night_s, 2),
            "total": round(bed_day_s + bed_night_s + liv_day_s + liv_night_s, 2),
        },
        "glb_sizes_bytes": {
            "bedroom_1": bed_glb_bytes,
            "living_room": liv_glb_bytes,
            "shared_exterior": ext_glb_bytes,
            "avatar": avatar_bytes,
            "two_rooms_plus_shared_total": two_room_total,
            "projected_whole_house_6_zones": projected_whole_house_bytes,
            "budget_limit_bytes": 80 * 1024 * 1024,
        },
        "merged_object_counts": {
            "bedroom_1_nodes": len(bed_final),
            "living_room_nodes": len(liv_final),
            "exterior_nodes": len(ext_objs),
        },
    }
    (PERF_OUT / "bake_2rooms_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TWO_ROOMS_REPORT:", json.dumps(report))


if __name__ == "__main__":
    main()
