"""Build the complete 6-zone single-storey home (~185.6 m2 net / ~201 m2 gross) in headless Blender 5.1.

Rooms & Cues:
- bedroom_1    ("bedroom")      : X [-2.82,  2.98], Y [-2.50,  2.50]  (29.0 m2)
- living_room  ("living_room")  : X [-9.30, -2.98], Y [-3.00,  3.00]  (37.9 m2)
- hallway      ("entryway")     : X [-4.84,  5.40], Y [ 3.16,  5.66]  (25.6 m2)
- kitchen      ("kitchen")      : X [-9.30, -5.00], Y [ 3.16, 11.50]  (35.9 m2)
- bathroom     (decorative)     : X [-4.84, -0.84], Y [ 5.82, 11.50]  (22.7 m2)
- bedroom_2    ("bedroom")      : X [-0.68,  5.40], Y [ 5.82, 11.50]  (34.5 m2)
Total net interior floor area: 185.6 m2 (~201 m2 with walls).

Texture tiering (Condition 2):
- Main surfaces (Oak floor, Plaster wall, Kitchen/Bathroom porcelain tile): 1024 px (1K)
- Small props (Furniture wood, procedural framed artwork, trim): 512 px
- Baked Day/Night Cycles lightmaps per room: 1024 x 1024 PNG (OpenImageDenoise)
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import bpy
from mathutils import Euler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_utils import (
    BAKE_SAMPLES,
    add_box,
    add_ceiling_fan,
    add_cylinder,
    add_pleated_curtain,
    apply_box_uv,
    clear_scene,
    export_selected_glb,
    fit_planar_uv,
    make_pbr_material,
    make_procedural_art_material,
    make_procedural_tile_material,
    merge_static_by_material,
    pack_lightmap_and_bake,
)

MAIN_TEX_RES = 1024
PROP_TEX_RES = 512
HOUSE_BAKE_RES = 1024

DEMO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_SRC = DEMO_ROOT / "assets_src" / "polyhaven"
ASSETS_OUT = DEMO_ROOT / "frontend" / "public" / "assets"
BAKED_OUT = ASSETS_OUT / "baked"
ENV_OUT = ASSETS_OUT / "env"
PERF_OUT = DEMO_ROOT / "perf"


def _setup_mats() -> dict[str, bpy.types.Material]:
    return {
        # 1K Main architectural surfaces
        "floor": make_pbr_material(
            "Mat_OakFloor",
            ASSETS_SRC / "laminate_floor_02",
            "laminate_floor_02_diff_1k.jpg",
            "laminate_floor_02_nor_gl_1k.jpg",
            "laminate_floor_02_arm_1k.jpg",
            max_tex_dim=MAIN_TEX_RES,
        ),
        "wall": make_pbr_material(
            "Mat_PlasterWall",
            ASSETS_SRC / "plastered_wall_04",
            "plastered_wall_04_diff_1k.jpg",
            "plastered_wall_04_nor_gl_1k.jpg",
            "plastered_wall_04_arm_1k.jpg",
            max_tex_dim=MAIN_TEX_RES,
        ),
        "kitchen_tile": make_procedural_tile_material(
            "Mat_KitchenTile",
            base_rgb=(0.78, 0.77, 0.74),
            grout_rgb=(0.55, 0.54, 0.52),
            grid_count=4,
            tex_res=MAIN_TEX_RES,
            roughness_tile=0.48,
        ),
        "bath_tile": make_procedural_tile_material(
            "Mat_BathTile",
            base_rgb=(0.86, 0.87, 0.86),
            grout_rgb=(0.64, 0.66, 0.66),
            grid_count=6,
            tex_res=MAIN_TEX_RES,
            roughness_tile=0.35,
        ),
        # 512 Small props & procedural artwork
        "wood": make_pbr_material(
            "Mat_WarmWood",
            ASSETS_SRC / "fine_grained_wood",
            "fine_grained_wood_col_1k.jpg",
            "fine_grained_wood_nor_gl_1k.jpg",
            "fine_grained_wood_arm_1k.jpg",
            brightness_gain=1.45,
            max_tex_dim=PROP_TEX_RES,
        ),
        "art_bed1": make_procedural_art_material("Mat_ArtBedroom1", motif="sage_horizon", tex_res=PROP_TEX_RES),
        "art_living": make_procedural_art_material("Mat_ArtLiving", motif="bauhaus_terracotta", tex_res=PROP_TEX_RES),
        "art_bed2": make_procedural_art_material("Mat_ArtBedroom2", motif="nordic_cobalt", tex_res=PROP_TEX_RES),
        "art_hall": make_procedural_art_material("Mat_ArtHallway", motif="botanical_arch", tex_res=PROP_TEX_RES),
        # Clean uniform PBRs (no image maps)
        "ceiling": make_pbr_material("Mat_CeilingWhite", base_color=(0.91, 0.90, 0.88, 1.0), roughness=0.88),
        "trim": make_pbr_material("Mat_BaseboardWhite", base_color=(0.86, 0.85, 0.83, 1.0), roughness=0.55),
        "linen": make_pbr_material("Mat_BeddingLinen", base_color=(0.85, 0.83, 0.79, 1.0), roughness=0.90),
        "duvet_sage": make_pbr_material("Mat_DuvetSage", base_color=(0.31, 0.44, 0.46, 1.0), roughness=0.88),
        "duvet_navy": make_pbr_material("Mat_DuvetNavy", base_color=(0.24, 0.31, 0.42, 1.0), roughness=0.88),
        "sofa": make_pbr_material("Mat_SofaCharcoal", base_color=(0.24, 0.27, 0.32, 1.0), roughness=0.90),
        "pillow_accent": make_pbr_material("Mat_AccentOchre", base_color=(0.66, 0.50, 0.30, 1.0), roughness=0.88),
        "rug_bed": make_pbr_material("Mat_RugCream", base_color=(0.69, 0.65, 0.59, 1.0), roughness=0.95),
        "rug_living": make_pbr_material("Mat_RugLiving", base_color=(0.56, 0.53, 0.48, 1.0), roughness=0.94),
        "rug_hall": make_pbr_material("Mat_RugHall", base_color=(0.43, 0.40, 0.36, 1.0), roughness=0.94),
        "curtain": make_pbr_material("Mat_CurtainSand", base_color=(0.76, 0.71, 0.63, 1.0), roughness=0.86),
        "brass": make_pbr_material("Mat_BrushedBrass", base_color=(0.76, 0.61, 0.34, 1.0), roughness=0.30, metallic=0.90),
        "steel": make_pbr_material("Mat_BrushedSteel", base_color=(0.68, 0.70, 0.73, 1.0), roughness=0.32, metallic=0.85),
        "appliance_dark": make_pbr_material("Mat_ApplianceDark", base_color=(0.10, 0.11, 0.13, 1.0), roughness=0.35, metallic=0.55),
        "cabinet_cream": make_pbr_material("Mat_CabinetCream", base_color=(0.82, 0.80, 0.76, 1.0), roughness=0.45),
        "quartz": make_pbr_material("Mat_CounterQuartz", base_color=(0.90, 0.89, 0.87, 1.0), roughness=0.22),
        "porcelain": make_pbr_material("Mat_Porcelain", base_color=(0.94, 0.94, 0.94, 1.0), roughness=0.16),
        "ac_body": make_pbr_material("Mat_ACShell", base_color=(0.88, 0.89, 0.91, 1.0), roughness=0.40),
        "ac_vent": make_pbr_material("Mat_ACVent", base_color=(0.12, 0.14, 0.16, 1.0), roughness=0.65),
        "ac_led": make_pbr_material(
            "Mat_AC_LED",
            base_color=(0.15, 0.85, 0.45, 1.0),
            roughness=0.2,
            emission_color=(0.20, 0.95, 0.50, 1.0),
            emission_strength=1.6,
        ),
        "lock_led": make_pbr_material(
            "Mat_DoorLock_LED",
            base_color=(0.12, 0.82, 0.45, 1.0),
            roughness=0.2,
            emission_color=(0.12, 0.92, 0.45, 1.0),
            emission_strength=2.0,
        ),
        "mirror_led": make_pbr_material(
            "Mat_MirrorLED",
            base_color=(0.92, 0.95, 1.0, 1.0),
            roughness=0.2,
            emission_color=(0.92, 0.95, 1.0, 1.0),
            emission_strength=1.2,
        ),
        "mirror_glass": make_pbr_material("Mat_MirrorGlass", base_color=(0.76, 0.82, 0.86, 1.0), roughness=0.05, metallic=0.92),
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
        "shower_glass": make_pbr_material("Mat_ShowerGlass", base_color=(0.60, 0.82, 0.89, 1.0), roughness=0.07, alpha=0.36),
        "frosted_glass": make_pbr_material("Mat_FrostedGlass", base_color=(0.84, 0.89, 0.92, 1.0), roughness=0.42, alpha=0.58),
        "patio": make_pbr_material("Mat_PatioStone", base_color=(0.62, 0.60, 0.57, 1.0), roughness=0.88),
        "hedge": make_pbr_material("Mat_GardenFoliage", base_color=(0.19, 0.34, 0.18, 1.0), roughness=0.90),
        "fence": make_pbr_material("Mat_GardenWall", base_color=(0.76, 0.74, 0.70, 1.0), roughness=0.86),
    }


def _add_ac_unit(prefix: str, loc: tuple[float, float, float], rot_z: float, mats: dict, room: str) -> None:
    """Place a baked AC shell + vent + unmerged oscillating louvre + status LED rotated around local Z."""
    # rot_z = 0 faces -Y (on a North wall); rot_z = +pi/2 faces +X (on a West wall)
    ca, sa = math.cos(rot_z), math.sin(rot_z)

    def _xform(dx: float, dy: float, dz: float) -> tuple[float, float, float]:
        return (loc[0] + dx * ca - dy * sa, loc[1] + dx * sa + dy * ca, loc[2] + dz)

    add_box(f"{prefix}_Body", _xform(0.0, 0.0, 0.0), (0.98, 0.24, 0.30), mats["ac_body"], room=room, bevel=0.025, rotation=(0.0, 0.0, rot_z), bake=True)
    add_box(f"{prefix}_Vent", _xform(0.0, -0.11, -0.10), (0.86, 0.04, 0.06), mats["ac_vent"], room=room, bevel=0.004, rotation=(0.0, 0.0, rot_z), bake=True)
    louvre = add_box(f"{prefix}_Louvre", _xform(0.0, -0.13, -0.12), (0.84, 0.02, 0.04), mats["ac_body"], room=room, bevel=0.003, rotation=(0.0, 0.0, rot_z), bake=True)
    louvre["no_merge"] = True
    add_box(f"{prefix}_LED", _xform(0.40, -0.125, -0.02), (0.025, 0.01, 0.015), mats["ac_led"], room=room, bevel=0.0, rotation=(0.0, 0.0, rot_z), bake=False)


def _add_wall_art(name_prefix: str, center: tuple[float, float, float], width: float, height: float, art_mat: bpy.types.Material, wood_mat: bpy.types.Material, room: str, normal_axis: str = "Y", facing_sign: int = 1) -> None:
    """Create framed canvas artwork using crisp [0,1]x[0,1] planar UVs on UV0."""
    offset = 0.018 * facing_sign
    if normal_axis == "Y":
        frame_size = (width + 0.07, 0.032, height + 0.07)
        canvas_size = (width, 0.014, height)
        canvas_loc = (center[0], center[1] + offset, center[2])
    else:
        frame_size = (0.032, width + 0.07, height + 0.07)
        canvas_size = (0.014, width, height)
        canvas_loc = (center[0] + offset, center[1], center[2])

    add_box(f"{name_prefix}_Frame", center, frame_size, wood_mat, room=room, bevel=0.008, uv_scale=1.35, bake=True)
    canvas = add_box(f"{name_prefix}_Canvas", canvas_loc, canvas_size, art_mat, room=room, bevel=0.0, bake=False)
    fit_planar_uv(canvas, normal_axis=normal_axis)


def _make_chair_template(mats: dict[str, bpy.types.Material]) -> bpy.types.Mesh:
    parts = [
        add_box("_chair_seat", (0.0, 0.0, 0.45), (0.44, 0.44, 0.05), mats["wood"], room="_tpl", bevel=0.01, uv_scale=1.35, bake=False),
        add_box("_chair_back", (0.0, 0.20, 0.72), (0.44, 0.045, 0.50), mats["wood"], room="_tpl", bevel=0.01, uv_scale=1.35, bake=False),
    ]
    for lx, ly in ((-0.18, -0.18), (0.18, -0.18), (-0.18, 0.18), (0.18, 0.18)):
        parts.append(add_box(f"_chair_leg_{lx}_{ly}", (lx, ly, 0.22), (0.04, 0.04, 0.44), mats["wood"], room="_tpl", bevel=0.005, uv_scale=1.35, bake=False))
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


def _make_stool_template(mats: dict[str, bpy.types.Material]) -> bpy.types.Mesh:
    parts = [
        add_cylinder("_st_seat", (0.0, 0.0, 0.66), 0.18, 0.045, mats["wood"], room="_tpl", vertices=18, bake=False),
        add_cylinder("_st_stem", (0.0, 0.0, 0.34), 0.028, 0.64, mats["steel"], room="_tpl", vertices=14, bake=False),
        add_cylinder("_st_base", (0.0, 0.0, 0.018), 0.19, 0.032, mats["steel"], room="_tpl", vertices=18, bake=False),
    ]
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        bpy.context.view_layer.objects.active = p
        p.select_set(True)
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


def build_shared_exterior(mats: dict[str, bpy.types.Material]) -> None:
    """Exterior stone terraces, raised planters, green hedges, and perimeter walls around all 4 sides."""
    r = "exterior"
    # South, East (Bedroom1 & Front Entry), and North courtyard terraces
    add_box("Ext_Patio_South", (-4.80, -5.20, -0.06), (12.0, 4.40, 0.08), mats["patio"], room=r, bevel=0.0, bake=False)
    add_box("Ext_Patio_East_Bed1", (5.00, 0.20, -0.06), (4.00, 6.40, 0.08), mats["patio"], room=r, bevel=0.0, bake=False)
    add_box("Ext_Patio_East_Upper", (7.10, 7.30, -0.06), (3.40, 10.60, 0.08), mats["patio"], room=r, bevel=0.0, bake=False)
    add_box("Ext_Patio_North", (-1.90, 13.70, -0.06), (17.20, 4.20, 0.08), mats["patio"], room=r, bevel=0.0, bake=False)
    # Recessed court masonry filler behind Bedroom 1 North wall (Y [2.66, 3.00])
    add_box("Ext_Court_Filler", (0.08, 2.83, 1.50), (5.80, 0.34, 3.00), mats["fence"], room=r, bevel=0.0, bake=False)

    # Raised garden planters & hedges visible out of every window
    planters = (
        ("S", (-6.80, -5.50, 0.22), (5.80, 0.75, 0.44), (-6.80, -5.50, 0.85), (5.60, 0.65, 0.90)),
        ("E1", (5.30, 0.60, 0.22), (0.75, 4.60, 0.44), (5.30, 0.60, 0.85), (0.65, 4.40, 0.90)),
        ("E2", (7.30, 8.95, 0.22), (0.75, 4.60, 0.44), (7.30, 8.95, 0.85), (0.65, 4.40, 0.90)),
        ("N1", (-6.95, 13.80, 0.22), (5.20, 0.75, 0.44), (-6.95, 13.80, 0.85), (5.00, 0.65, 0.90)),
        ("N2", (1.80, 13.80, 0.22), (6.00, 0.75, 0.44), (1.80, 13.80, 0.85), (5.80, 0.65, 0.90)),
    )
    for tag, p_loc, p_sz, h_loc, h_sz in planters:
        add_box(f"Ext_Planter_{tag}", p_loc, p_sz, mats["fence"], room=r, bevel=0.02, bake=False)
        add_box(f"Ext_Hedge_{tag}", h_loc, h_sz, mats["hedge"], room=r, bevel=0.08, bake=False)

    # Perimeter garden walls
    add_box("Ext_Wall_S", (-4.80, -6.90, 1.25), (12.0, 0.20, 2.50), mats["fence"], room=r, bevel=0.0, bake=False)
    add_box("Ext_Wall_E1", (6.50, -0.50, 1.25), (0.20, 11.6, 2.50), mats["fence"], room=r, bevel=0.0, bake=False)
    add_box("Ext_Wall_E2", (8.50, 8.00, 1.25), (0.20, 13.5, 2.50), mats["fence"], room=r, bevel=0.0, bake=False)
    add_box("Ext_Wall_N", (-1.90, 15.20, 1.25), (17.2, 0.20, 2.50), mats["fence"], room=r, bevel=0.0, bake=False)


def build_bedroom_1(mats: dict[str, bpy.types.Material], downlight_mesh: bpy.types.Mesh) -> None:
    """Author Bedroom 1 (X [-2.82, 2.98], Y [-2.50, 2.50], 29.0 m2)."""
    r = "bedroom_1"
    add_box("Bed1_Floor", (0.08, 0.0, -0.04), (5.80, 5.00, 0.08), mats["floor"], room=r, bevel=0.0, uv_scale=0.58)
    add_box("Bed1_Threshold", (-2.86, 0.85, -0.04), (0.10, 1.02, 0.08), mats["floor"], room=r, bevel=0.0, uv_scale=0.58)
    add_box("Bed1_Ceiling", (0.08, 0.0, 3.04), (5.80, 5.00, 0.08), mats["ceiling"], room=r, bevel=0.0, uv_scale=0.35)

    add_box("Bed1_Wall_N", (0.08, 2.58, 1.5), (6.00, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed1_Wall_S", (0.08, -2.58, 1.5), (6.00, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)

    # Self-contained West half-wall (X in [-2.90, -2.82]), doorway Y in [0.35, 1.35]
    add_box("Bed1_Wall_W_S", (-2.86, -1.075, 1.5), (0.08, 2.85, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed1_Wall_W_N", (-2.86, 1.925, 1.5), (0.08, 1.15, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed1_Wall_W_Top", (-2.86, 0.85, 2.56), (0.08, 1.00, 0.88), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)

    add_box("Bed1_Door_Frame_L", (-2.90, 0.33, 1.06), (0.19, 0.05, 2.12), mats["trim"], room=r, bevel=0.005)
    add_box("Bed1_Door_Frame_R", (-2.90, 1.37, 1.06), (0.19, 0.05, 2.12), mats["trim"], room=r, bevel=0.005)
    add_box("Bed1_Door_Frame_T", (-2.90, 0.85, 2.14), (0.19, 1.09, 0.06), mats["trim"], room=r, bevel=0.005)
    door = add_box("Bedroom1_Door_Leaf", (-2.42, 1.46, 1.05), (0.94, 0.045, 2.09), mats["wood"], room=r, bevel=0.008, uv_scale=1.35, rotation=(0.0, 0.0, math.radians(-12.0)))
    door["no_merge"] = True

    # East wall with window Y in [-0.30, 1.50]
    add_box("Bed1_Wall_E_S", (3.06, -1.40, 1.5), (0.16, 2.20, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed1_Wall_E_N", (3.06, 2.00, 1.5), (0.16, 1.00, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed1_Wall_E_Bot", (3.06, 0.60, 0.425), (0.16, 1.80, 0.85), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed1_Wall_E_Top", (3.06, 0.60, 2.69), (0.16, 1.80, 0.62), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed1_Win_Sill", (2.96, 0.60, 0.84), (0.16, 1.92, 0.05), mats["trim"], room=r, bevel=0.008)
    add_box("Bed1_Win_Mullion_C", (3.04, 0.60, 1.615), (0.06, 0.05, 1.53), mats["trim"], room=r, bevel=0.005)
    add_box("Bed1_Win_Mullion_T", (3.04, 0.60, 2.37), (0.08, 1.82, 0.05), mats["trim"], room=r, bevel=0.005)
    glass = add_box("Bed1_Win_Glass", (3.06, 0.60, 1.615), (0.015, 1.78, 1.50), mats["glass"], room=r, bevel=0.0, bake=False)
    glass.visible_shadow = False

    add_cylinder("Bed1_Curtain_Rod", (2.79, 0.60, 2.52), 0.016, 2.38, mats["brass"], room=r, rotation=(math.radians(90), 0.0, 0.0), bake=False)
    for cname, cy in (("Bedroom_Curtain_L", 1.62), ("Bedroom_Curtain_R", -0.42)):
        c = add_pleated_curtain(cname, (2.79, cy, 1.38), 0.44, 2.26, 0.09, mats["curtain"], room=r, axis="Y", pleats=6, bake=True)
        c["no_merge"] = True

    add_box("Bed1_Base_N", (0.08, 2.49, 0.06), (5.80, 0.02, 0.12), mats["trim"], room=r, bevel=0.004)
    add_box("Bed1_Base_S", (0.08, -2.49, 0.06), (5.80, 0.02, 0.12), mats["trim"], room=r, bevel=0.004)
    add_box("Bed1_Base_E", (2.97, 0.0, 0.06), (0.02, 5.00, 0.12), mats["trim"], room=r, bevel=0.004)

    add_box("Bed1_Rug", (0.25, 0.90, 0.008), (2.90, 2.40, 0.016), mats["rug_bed"], room=r, bevel=0.006)
    add_box("Bed1_Frame", (0.25, 1.44, 0.16), (1.82, 2.12, 0.24), mats["wood"], room=r, bevel=0.015, uv_scale=1.35)
    add_box("Bed1_Headboard", (0.25, 2.45, 0.62), (1.90, 0.09, 1.08), mats["wood"], room=r, bevel=0.02, uv_scale=1.35)
    add_box("Bed1_Mattress", (0.25, 1.44, 0.36), (1.72, 2.02, 0.22), mats["linen"], room=r, bevel=0.04)
    add_box("Bed1_Duvet", (0.25, 1.22, 0.40), (1.76, 1.48, 0.18), mats["duvet_sage"], room=r, bevel=0.045)
    add_box("Bed1_Pillow_L", (-0.18, 2.16, 0.51), (0.64, 0.42, 0.14), mats["linen"], room=r, bevel=0.045)
    add_box("Bed1_Pillow_R", (0.68, 2.16, 0.51), (0.64, 0.42, 0.14), mats["linen"], room=r, bevel=0.045)

    add_box("Bed1_Nightstand_L", (-0.98, 2.18, 0.27), (0.48, 0.46, 0.54), mats["wood"], room=r, bevel=0.014, uv_scale=1.35)
    add_box("Bed1_Nightstand_R", (1.48, 2.18, 0.27), (0.48, 0.46, 0.54), mats["wood"], room=r, bevel=0.014, uv_scale=1.35)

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

    add_ceiling_fan("Bedroom_Fan", (0.05, -0.10, 3.00), r, mats["steel"], mats["wood"], mats["ceiling"], drop_z=2.62)
    _add_ac_unit("Bedroom_AC", (-1.75, 2.38, 2.40), 0.0, mats, r)

    add_box("Bed1_Wardrobe", (-2.12, -2.06, 1.08), (1.30, 0.62, 2.16), mats["wood"], room=r, bevel=0.016, uv_scale=1.35)
    add_box("Bed1_Wardrobe_Gap", (-2.12, -1.745, 1.08), (0.015, 0.02, 2.08), mats["trim"], room=r, bevel=0.0)
    add_cylinder("Bed1_Ward_Handle_L", (-2.18, -1.73, 1.10), 0.012, 0.18, mats["brass"], room=r, bake=False)
    add_cylinder("Bed1_Ward_Handle_R", (-2.06, -1.73, 1.10), 0.012, 0.18, mats["brass"], room=r, bake=False)

    add_box("Bed1_Desk_Top", (1.65, -2.10, 0.74), (1.35, 0.62, 0.045), mats["wood"], room=r, bevel=0.01, uv_scale=1.35)
    for lx, ly in ((1.04, -2.35), (2.26, -2.35), (1.04, -1.85), (2.26, -1.85)):
        add_box(f"Bed1_Desk_Leg_{lx:.1f}_{ly:.1f}", (lx, ly, 0.36), (0.05, 0.05, 0.72), mats["steel"], room=r, bevel=0.005)
    add_cylinder("Bed1_Stool_Seat", (1.65, -1.48, 0.46), 0.21, 0.05, mats["duvet_sage"], room=r, bake=True)
    add_cylinder("Bed1_Stool_Stem", (1.65, -1.48, 0.23), 0.03, 0.44, mats["steel"], room=r, bake=False)
    add_cylinder("Bed1_Stool_Base", (1.65, -1.48, 0.02), 0.22, 0.03, mats["steel"], room=r, bake=False)
    _add_wall_art("Bed1_WallArt", (1.65, -2.48, 1.56), 0.72, 0.50, mats["art_bed1"], mats["wood"], r, normal_axis="Y", facing_sign=1)

    _place_instanced("Inst_Downlight_Bed1_0", downlight_mesh, (-1.65, -1.20, 2.99), 0.0, "downlight", r)
    _place_instanced("Inst_Downlight_Bed1_1", downlight_mesh, (1.75, 1.35, 2.99), 0.0, "downlight", r)


def build_living_room(mats: dict[str, bpy.types.Material], chair_mesh: bpy.types.Mesh, downlight_mesh: bpy.types.Mesh) -> None:
    """Author Living Room (X [-9.30, -2.98], Y [-3.00, 3.00], 37.9 m2) with West-centered lounge for full overview framing."""
    r = "living_room"
    add_box("Liv_Floor", (-6.14, 0.0, -0.04), (6.32, 6.00, 0.08), mats["floor"], room=r, bevel=0.0, uv_scale=0.58)
    add_box("Liv_Threshold_Bed", (-2.94, 0.85, -0.04), (0.10, 1.02, 0.08), mats["floor"], room=r, bevel=0.0, uv_scale=0.58)
    add_box("Liv_Threshold_Hall", (-3.975, 3.04, -0.04), (1.47, 0.10, 0.08), mats["floor"], room=r, bevel=0.0, uv_scale=0.58)
    add_box("Liv_Ceiling", (-6.14, 0.0, 3.04), (6.32, 6.00, 0.08), mats["ceiling"], room=r, bevel=0.0, uv_scale=0.35)

    # Self-contained East half-wall (X in [-2.98, -2.90], doorway Y [0.35, 1.35])
    add_box("Liv_Wall_E_S", (-2.94, -1.325, 1.5), (0.08, 3.35, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Wall_E_N", (-2.94, 2.175, 1.5), (0.08, 1.65, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Wall_E_Top", (-2.94, 0.85, 2.56), (0.08, 1.00, 0.88), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)

    # North half-wall (Y in [3.00, 3.08], open archway to Hallway X in [-4.70, -3.25])
    add_box("Liv_Wall_N_W", (-7.04, 3.04, 1.5), (4.68, 0.08, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Wall_N_E", (-3.075, 3.04, 1.5), (0.35, 0.08, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Wall_N_Top", (-3.975, 3.04, 2.62), (1.45, 0.08, 0.76), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Arch_Frame_L", (-4.72, 3.08, 1.12), (0.05, 0.19, 2.24), mats["trim"], room=r, bevel=0.005)
    add_box("Liv_Arch_Frame_R", (-3.23, 3.08, 1.12), (0.05, 0.19, 2.24), mats["trim"], room=r, bevel=0.005)
    add_box("Liv_Arch_Frame_T", (-3.975, 3.08, 2.26), (1.54, 0.19, 0.06), mats["trim"], room=r, bevel=0.005)

    # West exterior wall
    add_box("Liv_Wall_W", (-9.38, 0.0, 1.5), (0.16, 6.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)

    # South wall with wide garden window shifted West (X in [-8.10, -5.50], center -6.80)
    add_box("Liv_Wall_S_W", (-8.74, -3.08, 1.5), (1.28, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Wall_S_E", (-4.20, -3.08, 1.5), (2.60, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Wall_S_Bot", (-6.80, -3.08, 0.35), (2.60, 0.16, 0.70), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Wall_S_Top", (-6.80, -3.08, 2.70), (2.60, 0.16, 0.60), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Liv_Win_Sill", (-6.80, -2.98, 0.69), (2.72, 0.16, 0.05), mats["trim"], room=r, bevel=0.008)
    add_box("Liv_Win_Mullion_C", (-6.80, -3.06, 1.55), (0.05, 0.06, 1.70), mats["trim"], room=r, bevel=0.005)
    add_box("Liv_Win_Mullion_T", (-6.80, -3.06, 2.39), (2.62, 0.08, 0.05), mats["trim"], room=r, bevel=0.005)
    glass = add_box("Liv_Win_Glass", (-6.80, -3.08, 1.55), (2.56, 0.015, 1.66), mats["glass"], room=r, bevel=0.0, bake=False)
    glass.visible_shadow = False

    add_cylinder("Liv_Curtain_Rod", (-6.80, -2.80, 2.54), 0.016, 3.30, mats["brass"], room=r, rotation=(0.0, math.radians(90), 0.0), bake=False)
    for cname, cx in (("Living_Curtain_L", -8.22), ("Living_Curtain_R", -5.38)):
        c = add_pleated_curtain(cname, (cx, -2.80, 1.38), 0.56, 2.28, 0.09, mats["curtain"], room=r, axis="X", pleats=7, bake=True)
        c["no_merge"] = True

    add_box("Liv_Base_N_W", (-7.04, 2.99, 0.06), (4.60, 0.02, 0.12), mats["trim"], room=r, bevel=0.004)
    add_box("Liv_Base_W", (-9.29, 0.0, 0.06), (0.02, 6.00, 0.12), mats["trim"], room=r, bevel=0.004)
    add_box("Liv_Base_S_W", (-8.70, -2.99, 0.06), (1.20, 0.02, 0.12), mats["trim"], room=r, bevel=0.004)
    add_box("Liv_Base_S_E", (-4.24, -2.99, 0.06), (2.52, 0.02, 0.12), mats["trim"], room=r, bevel=0.004)

    # Lounge Zone shifted West (center X = -6.80) so TV + both South Curtains fit Living Overview
    add_box("Living_Rug", (-6.80, 0.35, 0.008), (3.40, 2.75, 0.016), mats["rug_living"], room=r, bevel=0.006)
    add_box("Sofa_Base", (-6.80, -0.55, 0.22), (2.30, 0.88, 0.26), mats["sofa"], room=r, bevel=0.02)
    add_box("Sofa_Back", (-6.80, -0.92, 0.56), (2.30, 0.20, 0.62), mats["sofa"], room=r, bevel=0.03)
    add_box("Sofa_Arm_L", (-7.85, -0.55, 0.44), (0.20, 0.88, 0.42), mats["sofa"], room=r, bevel=0.025)
    add_box("Sofa_Arm_R", (-5.75, -0.55, 0.44), (0.20, 0.88, 0.42), mats["sofa"], room=r, bevel=0.025)
    for idx, cx in enumerate((-7.45, -6.80, -6.15)):
        add_box(f"Sofa_Cushion_{idx}", (cx, -0.49, 0.39), (0.62, 0.68, 0.14), mats["sofa"], room=r, bevel=0.035)
    add_box("Sofa_Pillow_L", (-7.57, -0.74, 0.62), (0.40, 0.14, 0.34), mats["pillow_accent"], room=r, bevel=0.035, rotation=(math.radians(-12), 0.0, 0.0))
    add_box("Sofa_Pillow_R", (-6.03, -0.74, 0.62), (0.40, 0.14, 0.34), mats["pillow_accent"], room=r, bevel=0.035, rotation=(math.radians(-12), 0.0, 0.0))

    add_box("Coffee_Table_Top", (-6.80, 0.72, 0.42), (1.30, 0.70, 0.045), mats["wood"], room=r, bevel=0.012, uv_scale=1.35)
    for lx, ly in ((-7.37, 0.43), (-6.23, 0.43), (-7.37, 1.01), (-6.23, 1.01)):
        add_box(f"CT_Leg_{lx:.2f}_{ly:.2f}", (lx, ly, 0.20), (0.045, 0.045, 0.40), mats["steel"], room=r, bevel=0.005)
    add_box("Coffee_Book_1", (-6.70, 0.72, 0.46), (0.28, 0.22, 0.032), mats["linen"], room=r, bevel=0.004)
    add_box("Coffee_Book_2", (-6.67, 0.70, 0.49), (0.24, 0.18, 0.026), mats["duvet_sage"], room=r, bevel=0.004)

    # 65" Smart TV + Console (North wall, West of Hallway archway)
    add_box("TV_Console", (-6.80, 2.66, 0.26), (2.20, 0.48, 0.52), mats["wood"], room=r, bevel=0.014, uv_scale=1.35)
    add_box("Living_TV_Frame", (-6.80, 2.94, 1.24), (1.54, 0.05, 0.90), mats["tv_frame"], room=r, bevel=0.008, bake=False)
    tv_scr = add_box("Living_TV_Screen", (-6.80, 2.91, 1.24), (1.46, 0.015, 0.82), mats["tv_screen"], room=r, bevel=0.0, bake=False)
    tv_scr["no_merge"] = True

    lamp_root = bpy.data.objects.new("Living_Lamp", None)
    bpy.context.collection.objects.link(lamp_root)
    lamp_root.location = (-8.50, -0.45, 0.0)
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

    add_ceiling_fan("Living_Fan", (-6.80, 0.25, 3.00), r, mats["steel"], mats["wood"], mats["ceiling"], drop_z=2.62)
    _add_ac_unit("Living_AC", (-8.65, 2.86, 2.40), 0.0, mats, r)
    _add_wall_art("Liv_WallArt", (-9.28, 0.25, 1.62), 1.05, 0.66, mats["art_living"], mats["wood"], r, normal_axis="X", facing_sign=1)

    # Dining Nook + 4 Instanced Chairs (South-East corner)
    add_box("Dining_Table_Top", (-4.10, -1.75, 0.75), (1.28, 0.86, 0.045), mats["wood"], room=r, bevel=0.012, uv_scale=1.35)
    for lx, ly in ((-4.64, -2.09), (-3.56, -2.09), (-4.64, -1.41), (-3.56, -1.41)):
        add_box(f"Dining_Leg_{lx:.2f}_{ly:.2f}", (lx, ly, 0.365), (0.05, 0.05, 0.73), mats["steel"], room=r, bevel=0.005)
    for idx, (loc, rz) in enumerate((
        ((-4.10, -2.40, 0.0), 0.0),
        ((-4.10, -1.10, 0.0), math.pi),
        ((-4.95, -1.75, 0.0), -math.pi * 0.5),
        ((-3.25, -1.75, 0.0), math.pi * 0.5),
    )):
        _place_instanced(f"Inst_Chair_Liv_{idx}", chair_mesh, loc, rz, "chair", r)

    _place_instanced("Inst_Downlight_Liv_0", downlight_mesh, (-8.30, -1.55, 2.99), 0.0, "downlight", r)
    _place_instanced("Inst_Downlight_Liv_1", downlight_mesh, (-4.15, 1.85, 2.99), 0.0, "downlight", r)


def build_kitchen(mats: dict[str, bpy.types.Material], stool_mesh: bpy.types.Mesh, downlight_mesh: bpy.types.Mesh) -> None:
    """Author Kitchen (X [-9.30, -5.00], Y [3.16, 11.50], 35.9 m2)."""
    r = "kitchen"
    add_box("Kit_Floor", (-7.15, 7.33, -0.04), (4.30, 8.34, 0.08), mats["kitchen_tile"], room=r, bevel=0.0, uv_scale=0.55)
    add_box("Kit_Threshold_Hall", (-4.96, 4.30, -0.04), (0.10, 1.32, 0.08), mats["kitchen_tile"], room=r, bevel=0.0, uv_scale=0.55)
    add_box("Kit_Ceiling", (-7.15, 7.33, 3.04), (4.30, 8.34, 0.08), mats["ceiling"], room=r, bevel=0.0, uv_scale=0.35)

    # South half-wall (Y [3.08, 3.16]) & West exterior wall (X=-9.38)
    add_box("Kit_Wall_S", (-7.15, 3.12, 1.5), (4.30, 0.08, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Kit_Wall_W", (-9.38, 7.33, 1.5), (0.16, 8.50, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)

    # East half-wall (X in [-5.00, -4.92]): Kitchen<->Hallway doorway Y [3.65, 4.95], rest solid to Bathroom partition
    add_box("Kit_Wall_E_S", (-4.96, 3.405, 1.5), (0.08, 0.49, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Kit_Wall_E_Top", (-4.96, 4.30, 2.62), (0.08, 1.30, 0.76), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Kit_Wall_E_N", (-4.96, 8.225, 1.5), (0.08, 6.55, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Kit_Door_Frame_L", (-4.92, 3.63, 1.12), (0.19, 0.05, 2.24), mats["trim"], room=r, bevel=0.005)
    add_box("Kit_Door_Frame_R", (-4.92, 4.97, 1.12), (0.19, 0.05, 2.24), mats["trim"], room=r, bevel=0.005)
    add_box("Kit_Door_Frame_T", (-4.92, 4.30, 2.26), (0.19, 1.39, 0.06), mats["trim"], room=r, bevel=0.005)

    # North exterior wall with sink garden window (X [-7.95, -6.15], Z [1.05, 2.40])
    add_box("Kit_Wall_N_W", (-8.665, 11.58, 1.5), (1.43, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Kit_Wall_N_E", (-5.575, 11.58, 1.5), (1.15, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Kit_Wall_N_Bot", (-7.05, 11.58, 0.525), (1.80, 0.16, 1.05), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Kit_Wall_N_Top", (-7.05, 11.58, 2.70), (1.80, 0.16, 0.60), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Kit_Win_Sill", (-7.05, 11.48, 1.04), (1.92, 0.16, 0.05), mats["trim"], room=r, bevel=0.008)
    add_box("Kit_Win_Mull_C", (-7.05, 11.56, 1.72), (0.05, 0.06, 1.35), mats["trim"], room=r, bevel=0.005)
    glass = add_box("Kit_Win_Glass", (-7.05, 11.58, 1.72), (1.76, 0.015, 1.33), mats["glass"], room=r, bevel=0.0, bake=False)
    glass.visible_shadow = False

    add_cylinder("Kit_Curtain_Rod", (-7.05, 11.32, 2.52), 0.015, 2.45, mats["brass"], room=r, rotation=(0.0, math.radians(90), 0.0), bake=False)
    for cname, cx in (("Kitchen_Curtain_L", -8.08), ("Kitchen_Curtain_R", -6.02)):
        c = add_pleated_curtain(cname, (cx, 11.32, 1.78), 0.36, 1.44, 0.07, mats["curtain"], room=r, axis="X", pleats=5, bake=True)
        c["no_merge"] = True

    # L-Shaped Cabinets & Appliances
    add_box("Kit_Cab_Base_W", (-8.96, 8.85, 0.43), (0.68, 4.90, 0.86), mats["cabinet_cream"], room=r, bevel=0.012)
    add_box("Kit_Counter_W", (-8.94, 8.85, 0.88), (0.72, 4.94, 0.045), mats["quartz"], room=r, bevel=0.008)
    add_box("Kit_Cab_Upper_W", (-9.10, 9.20, 2.02), (0.40, 4.10, 0.72), mats["cabinet_cream"], room=r, bevel=0.012)
    add_box("Kit_Cooktop", (-8.92, 8.50, 0.91), (0.56, 0.86, 0.02), mats["appliance_dark"], room=r, bevel=0.004, bake=False)
    add_box("Kit_Range_Hood", (-9.02, 8.50, 2.15), (0.52, 0.92, 0.24), mats["steel"], room=r, bevel=0.01)
    add_box("Kit_Range_Flue", (-9.15, 8.50, 2.64), (0.26, 0.32, 0.74), mats["steel"], room=r, bevel=0.005)
    add_box("Kit_Fridge_Body", (-8.86, 5.85, 1.02), (0.86, 0.92, 2.04), mats["steel"], room=r, bevel=0.018)
    add_box("Kit_Fridge_Gap", (-8.425, 5.85, 1.02), (0.015, 0.02, 1.98), mats["appliance_dark"], room=r, bevel=0.0, bake=False)

    add_box("Kit_Cab_Base_N", (-7.15, 11.16, 0.43), (4.30, 0.68, 0.86), mats["cabinet_cream"], room=r, bevel=0.012)
    add_box("Kit_Counter_N", (-7.15, 11.14, 0.88), (4.30, 0.72, 0.045), mats["quartz"], room=r, bevel=0.008)
    add_box("Kit_Sink_Basin", (-7.05, 11.12, 0.89), (0.84, 0.50, 0.03), mats["steel"], room=r, bevel=0.005)
    add_cylinder("Kit_Faucet_Post", (-7.05, 11.38, 1.04), 0.018, 0.28, mats["steel"], room=r, bake=False)

    # Central Prep Island + 3 Instanced Barstools (shifted Y=8.15 so barstools show cleanly beside island)
    add_box("Kit_Island_Base", (-6.95, 8.15, 0.43), (0.96, 2.24, 0.86), mats["wood"], room=r, bevel=0.015, uv_scale=1.35)
    add_box("Kit_Island_Top", (-6.88, 8.15, 0.88), (1.16, 2.34, 0.045), mats["quartz"], room=r, bevel=0.01)
    for idx, sy in enumerate((7.35, 8.15, 8.95)):
        _place_instanced(f"Inst_Stool_Kit_{idx}", stool_mesh, (-6.02, sy, 0.0), 0.0, "stool", r)

    # Island Pendant Lamp (controlled Kitchen lamp)
    lamp_root = bpy.data.objects.new("Kitchen_Lamp", None)
    bpy.context.collection.objects.link(lamp_root)
    lamp_root.location = (-6.88, 8.15, 3.00)
    lamp_root["room"] = r
    add_cylinder("Kitchen_Lamp_Cord", (0.0, 0.0, -0.45), 0.012, 0.90, mats["steel"], room=r, bake=False, parent=lamp_root)
    add_cylinder("Kitchen_Lamp_Bulb", (0.0, 0.0, -0.94), 0.045, 0.06, mats["lamp_bulb"], room=r, bake=False, parent=lamp_root)
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.26, radius2=0.12, depth=0.22, location=(0.0, 0.0, -0.92))
    k_shade = bpy.context.active_object
    k_shade.name = "Kitchen_Lamp_Shade"
    for p in k_shade.data.polygons:
        p.use_smooth = True
    k_shade.data.materials.append(mats["lamp_shade"])
    apply_box_uv(k_shade, scale=1.0)
    k_shade["room"] = r
    k_shade["bake_lightmap"] = False
    k_shade.parent = lamp_root

    add_ceiling_fan("Kitchen_Fan", (-6.80, 5.75, 3.00), r, mats["steel"], mats["wood"], mats["ceiling"], drop_z=2.62)
    _add_ac_unit("Kitchen_AC", (-5.55, 11.38, 2.40), 0.0, mats, r)
    _place_instanced("Inst_Downlight_Kit_0", downlight_mesh, (-8.05, 4.10, 2.99), 0.0, "downlight", r)
    _place_instanced("Inst_Downlight_Kit_1", downlight_mesh, (-5.70, 9.60, 2.99), 0.0, "downlight", r)


def build_hallway(mats: dict[str, bpy.types.Material], downlight_mesh: bpy.types.Mesh) -> None:
    """Author Hallway / Entryway (X [-4.84, 5.40], Y [3.16, 5.66], 25.6 m2) with Smart Front Door Lock."""
    r = "hallway"
    add_box("Hall_Floor", (0.28, 4.41, -0.04), (10.24, 2.50, 0.08), mats["floor"], room=r, bevel=0.0, uv_scale=0.58)
    add_box("Hall_Thresh_Bath", (-2.85, 5.70, -0.04), (1.02, 0.10, 0.08), mats["floor"], room=r, bevel=0.0, uv_scale=0.58)
    add_box("Hall_Thresh_Bed2", (1.10, 5.70, -0.04), (1.02, 0.10, 0.08), mats["floor"], room=r, bevel=0.0, uv_scale=0.58)
    add_box("Hall_Ceiling", (0.28, 4.41, 3.04), (10.24, 2.50, 0.08), mats["ceiling"], room=r, bevel=0.0, uv_scale=0.35)

    # West half-wall (X in [-4.92, -4.84], Kitchen doorway Y [3.65, 4.95])
    add_box("Hall_Wall_W_S", (-4.88, 3.405, 1.5), (0.08, 0.49, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_W_Top", (-4.88, 4.30, 2.62), (0.08, 1.30, 0.76), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_W_N", (-4.88, 5.305, 1.5), (0.08, 0.71, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)

    # South half-wall (Y [3.08, 3.16] behind Living Room/Bed1, doorway archway to Living X [-4.70, -3.25])
    add_box("Hall_Wall_S_W", (-4.77, 3.12, 1.5), (0.14, 0.08, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_S_Top", (-3.975, 3.12, 2.62), (1.45, 0.08, 0.76), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_S_Mid", (0.115, 3.12, 1.5), (6.73, 0.08, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    # East exterior extension on South side (X [3.48, 5.48], window looking out onto East garden patio!)
    add_box("Hall_Wall_S_ExtL", (3.59, 3.08, 1.5), (0.22, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_S_ExtR", (5.14, 3.08, 1.5), (0.68, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_S_WBot", (4.25, 3.08, 0.425), (1.10, 0.16, 0.85), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_S_WTop", (4.25, 3.08, 2.70), (1.10, 0.16, 0.60), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    h_glass = add_box("Hall_Win_Glass", (4.25, 3.08, 1.62), (1.06, 0.015, 1.50), mats["glass"], room=r, bevel=0.0, bake=False)
    h_glass.visible_shadow = False

    # North half-wall (Y [5.66, 5.74]): Bathroom doorway X [-3.35, -2.35], Bedroom 2 doorway X [+0.60, +1.60]
    add_box("Hall_Wall_N_1", (-4.095, 5.70, 1.5), (1.49, 0.08, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_N_Top1", (-2.85, 5.70, 2.56), (1.00, 0.08, 0.88), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_N_2", (-0.875, 5.70, 1.5), (2.95, 0.08, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_N_Top2", (1.10, 5.70, 2.56), (1.00, 0.08, 0.88), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_N_3", (3.50, 5.70, 1.5), (3.80, 0.08, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)

    # East Exterior Front Entry Wall (X=5.48) + Entry Door + Animated Smart Door Lock
    add_box("Hall_Wall_E_S", (5.48, 3.475, 1.5), (0.16, 0.95, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_E_N", (5.48, 5.31, 1.5), (0.16, 0.82, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Wall_E_Top", (5.48, 4.425, 2.56), (0.16, 0.95, 0.88), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Hall_Entry_Door", (5.45, 4.425, 1.06), (0.06, 0.94, 2.12), mats["wood"], room=r, bevel=0.008, uv_scale=1.35)
    add_box("Hall_Entry_Handle", (5.39, 4.06, 1.02), (0.06, 0.14, 0.03), mats["brass"], room=r, bevel=0.004, bake=False)
    add_box("Hall_DoorLock_Body", (5.39, 4.06, 1.18), (0.045, 0.085, 0.16), mats["appliance_dark"], room=r, bevel=0.005, bake=False)
    bolt = add_box("Hall_DoorLock_Bolt", (5.41, 3.96, 1.18), (0.025, 0.06, 0.035), mats["steel"], room=r, bevel=0.003, bake=False)
    bolt["no_merge"] = True
    led = add_box("Hall_DoorLock_LED", (5.365, 4.06, 1.22), (0.008, 0.03, 0.02), mats["lock_led"], room=r, bevel=0.0, bake=False)
    led["no_merge"] = True

    # Runner rug, Console Table, Bench & Framed Botanical Art
    add_box("Hall_Runner_Rug", (0.20, 4.40, 0.008), (7.60, 1.25, 0.016), mats["rug_hall"], room=r, bevel=0.005)
    add_box("Hall_Console_Top", (2.30, 3.44, 0.78), (1.35, 0.42, 0.045), mats["wood"], room=r, bevel=0.01, uv_scale=1.35)
    for lx, ly in ((1.70, 3.26), (2.90, 3.26), (1.70, 3.60), (2.90, 3.60)):
        add_box(f"Hall_Con_Leg_{lx:.1f}_{ly:.1f}", (lx, ly, 0.38), (0.04, 0.04, 0.76), mats["steel"], room=r, bevel=0.004)
    add_box("Hall_Bench", (-0.85, 5.36, 0.44), (1.30, 0.44, 0.10), mats["wood"], room=r, bevel=0.012, uv_scale=1.35)
    for lx in (-1.40, -0.30):
        add_box(f"Hall_Bench_Leg_{lx:.1f}", (lx, 5.36, 0.20), (0.05, 0.38, 0.40), mats["steel"], room=r, bevel=0.004)
    _add_wall_art("Hall_WallArt", (-0.85, 5.64, 1.56), 0.76, 0.96, mats["art_hall"], mats["wood"], r, normal_axis="Y", facing_sign=-1)

    # Hall Pendant Lamp + Wall AC
    lamp_root = bpy.data.objects.new("Hall_Lamp", None)
    bpy.context.collection.objects.link(lamp_root)
    lamp_root.location = (2.30, 4.40, 3.00)
    lamp_root["room"] = r
    add_cylinder("Hall_Lamp_Rod", (0.0, 0.0, -0.32), 0.014, 0.64, mats["brass"], room=r, bake=False, parent=lamp_root)
    add_cylinder("Hall_Lamp_Bulb", (0.0, 0.0, -0.68), 0.04, 0.05, mats["lamp_bulb"], room=r, bake=False, parent=lamp_root)
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.22, radius2=0.13, depth=0.20, location=(0.0, 0.0, -0.66))
    h_shade = bpy.context.active_object
    h_shade.name = "Hall_Lamp_Shade"
    for p in h_shade.data.polygons:
        p.use_smooth = True
    h_shade.data.materials.append(mats["lamp_shade"])
    apply_box_uv(h_shade, scale=1.0)
    h_shade["room"] = r
    h_shade["bake_lightmap"] = False
    h_shade.parent = lamp_root

    _add_ac_unit("Hall_AC", (4.10, 5.52, 2.40), 0.0, mats, r)
    add_ceiling_fan("Hall_Fan", (-1.10, 4.40, 3.00), r, mats["steel"], mats["wood"], mats["ceiling"], drop_z=2.62)
    _place_instanced("Inst_Downlight_Hall_0", downlight_mesh, (-3.90, 4.40, 2.99), 0.0, "downlight", r)
    _place_instanced("Inst_Downlight_Hall_1", downlight_mesh, (0.30, 4.40, 2.99), 0.0, "downlight", r)
    _place_instanced("Inst_Downlight_Hall_2", downlight_mesh, (4.20, 4.40, 2.99), 0.0, "downlight", r)


def build_bathroom(mats: dict[str, bpy.types.Material], downlight_mesh: bpy.types.Mesh) -> None:
    """Author decorative Bathroom (X [-4.84, -0.84], Y [5.82, 11.50], 22.7 m2) — no smart devices on panel."""
    r = "bathroom"
    add_box("Bath_Floor", (-2.84, 8.66, -0.04), (4.00, 5.68, 0.08), mats["bath_tile"], room=r, bevel=0.0, uv_scale=0.65)
    add_box("Bath_Ceiling", (-2.84, 8.66, 3.04), (4.00, 5.68, 0.08), mats["ceiling"], room=r, bevel=0.0, uv_scale=0.35)

    # West, East, and South half-walls (doorway X [-3.35, -2.35])
    add_box("Bath_Wall_W", (-4.88, 8.66, 1.5), (0.08, 5.68, 3.0), mats["bath_tile"], room=r, bevel=0.0, uv_scale=0.45)
    add_box("Bath_Wall_E", (-0.80, 8.66, 1.5), (0.08, 5.68, 3.0), mats["bath_tile"], room=r, bevel=0.0, uv_scale=0.45)
    add_box("Bath_Wall_S_W", (-4.095, 5.78, 1.5), (1.49, 0.08, 3.0), mats["bath_tile"], room=r, bevel=0.0, uv_scale=0.45)
    add_box("Bath_Wall_S_Top", (-2.85, 5.78, 2.56), (1.00, 0.08, 0.88), mats["bath_tile"], room=r, bevel=0.0, uv_scale=0.45)
    add_box("Bath_Wall_S_E", (-1.595, 5.78, 1.5), (1.51, 0.08, 3.0), mats["bath_tile"], room=r, bevel=0.0, uv_scale=0.45)

    add_box("Bath_Door_Frame_L", (-3.37, 5.74, 1.06), (0.05, 0.19, 2.12), mats["trim"], room=r, bevel=0.005)
    add_box("Bath_Door_Frame_R", (-2.33, 5.74, 1.06), (0.05, 0.19, 2.12), mats["trim"], room=r, bevel=0.005)
    add_box("Bath_Door_Frame_T", (-2.85, 5.74, 2.14), (1.09, 0.19, 0.06), mats["trim"], room=r, bevel=0.005)
    door = add_box("Bathroom_Door_Leaf", (-2.24, 6.26, 1.05), (0.045, 0.94, 2.09), mats["wood"], room=r, bevel=0.008, uv_scale=1.35, rotation=(0.0, 0.0, math.radians(-12.0)))
    door["no_merge"] = True

    # North wall with frosted window (X [-3.40, -2.10], Z [1.25, 2.35])
    add_box("Bath_Wall_N_W", (-4.12, 11.58, 1.5), (1.44, 0.16, 3.0), mats["bath_tile"], room=r, bevel=0.0, uv_scale=0.45)
    add_box("Bath_Wall_N_E", (-1.47, 11.58, 1.5), (1.26, 0.16, 3.0), mats["bath_tile"], room=r, bevel=0.0, uv_scale=0.45)
    add_box("Bath_Wall_N_Bot", (-2.75, 11.58, 0.625), (1.30, 0.16, 1.25), mats["bath_tile"], room=r, bevel=0.0, uv_scale=0.45)
    add_box("Bath_Wall_N_Top", (-2.75, 11.58, 2.675), (1.30, 0.16, 0.65), mats["bath_tile"], room=r, bevel=0.0, uv_scale=0.45)
    f_glass = add_box("Bath_Win_Frosted", (-2.75, 11.58, 1.80), (1.26, 0.02, 1.06), mats["frosted_glass"], room=r, bevel=0.0, bake=False)
    f_glass.visible_shadow = False

    # Vanity Cabinet + Mirror + Tub + Walk-In Glass Shower
    add_box("Bath_Vanity_Cab", (-1.18, 8.20, 0.42), (0.64, 1.65, 0.84), mats["wood"], room=r, bevel=0.015, uv_scale=1.35)
    add_box("Bath_Vanity_Top", (-1.18, 8.20, 0.86), (0.68, 1.70, 0.045), mats["quartz"], room=r, bevel=0.008)
    add_cylinder("Bath_Vessel_Sink", (-1.16, 8.20, 0.94), 0.24, 0.13, mats["porcelain"], room=r, vertices=24, bake=True)
    add_box("Bath_Mirror_Back", (-0.86, 8.20, 1.65), (0.03, 1.38, 0.94), mats["mirror_led"], room=r, bevel=0.0, bake=False)
    add_box("Bath_Mirror_Face", (-0.88, 8.20, 1.65), (0.015, 1.32, 0.88), mats["mirror_glass"], room=r, bevel=0.003, bake=False)

    add_box("Bath_Tub_Outer", (-4.18, 10.10, 0.30), (0.90, 1.76, 0.60), mats["porcelain"], room=r, bevel=0.08)
    add_cylinder("Bath_Tub_Filler", (-4.68, 10.10, 0.44), 0.024, 0.88, mats["steel"], room=r, bake=False)
    add_box("Bath_Shower_Tray", (-4.12, 7.20, 0.04), (1.40, 1.35, 0.08), mats["porcelain"], room=r, bevel=0.01)
    sh_glass = add_box("Bath_Shower_Glass", (-3.42, 7.20, 1.12), (0.02, 1.30, 2.08), mats["shower_glass"], room=r, bevel=0.0, bake=False)
    sh_glass.visible_shadow = False
    # Brushed chrome perimeter frame & return lip so walk-in shower glass is clearly legible
    add_box("Bath_Shower_Frame_Top", (-3.42, 7.20, 2.16), (0.045, 1.34, 0.04), mats["steel"], room=r, bevel=0.004, bake=False)
    add_box("Bath_Shower_Frame_Bot", (-3.42, 7.20, 0.09), (0.045, 1.34, 0.03), mats["steel"], room=r, bevel=0.004, bake=False)
    add_box("Bath_Shower_Frame_Post", (-3.42, 7.85, 1.12), (0.045, 0.045, 2.10), mats["steel"], room=r, bevel=0.004, bake=False)
    add_box("Bath_Shower_Frame_Wall", (-3.42, 6.53, 1.12), (0.045, 0.045, 2.10), mats["steel"], room=r, bevel=0.004, bake=False)
    add_cylinder("Bath_Shower_Handle", (-3.37, 7.62, 1.08), 0.014, 0.34, mats["steel"], room=r, bake=False)
    sh_ret = add_box("Bath_Shower_Glass_Side", (-4.12, 7.86, 1.12), (0.42, 0.02, 2.08), mats["shower_glass"], room=r, bevel=0.0, bake=False)
    sh_ret.visible_shadow = False
    add_box("Bath_Shower_Side_Top", (-4.12, 7.86, 2.16), (0.44, 0.045, 0.04), mats["steel"], room=r, bevel=0.004, bake=False)
    add_cylinder("Bath_Shower_Head", (-4.55, 7.20, 2.15), 0.14, 0.025, mats["steel"], room=r, bake=False)
    add_box("Bath_Toilet_Seat", (-1.26, 10.50, 0.22), (0.64, 0.46, 0.42), mats["porcelain"], room=r, bevel=0.05)
    add_box("Bath_Toilet_Tank", (-1.00, 10.50, 0.60), (0.20, 0.44, 0.48), mats["porcelain"], room=r, bevel=0.02)

    _place_instanced("Inst_Downlight_Bath_0", downlight_mesh, (-2.80, 7.40, 2.99), 0.0, "downlight", r)
    _place_instanced("Inst_Downlight_Bath_1", downlight_mesh, (-2.80, 10.10, 2.99), 0.0, "downlight", r)


def build_bedroom_2(mats: dict[str, bpy.types.Material], chair_mesh: bpy.types.Mesh, downlight_mesh: bpy.types.Mesh) -> None:
    """Author Bedroom 2 (X [-0.68, 5.40], Y [5.82, 11.50], 34.5 m2; cue maps to 'bedroom')."""
    r = "bedroom_2"
    add_box("Bed2_Floor", (2.36, 8.66, -0.04), (6.08, 5.68, 0.08), mats["floor"], room=r, bevel=0.0, uv_scale=0.58)
    add_box("Bed2_Ceiling", (2.36, 8.66, 3.04), (6.08, 5.68, 0.08), mats["ceiling"], room=r, bevel=0.0, uv_scale=0.35)

    # West half-wall (X [-0.76, -0.68]), South half-wall (Y [5.74, 5.82], doorway X [+0.60, +1.60])
    add_box("Bed2_Wall_W", (-0.72, 8.66, 1.5), (0.08, 5.68, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed2_Wall_N", (2.36, 11.58, 1.5), (6.24, 0.16, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed2_Wall_S_W", (-0.04, 5.78, 1.5), (1.28, 0.08, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed2_Wall_S_Top", (1.10, 5.78, 2.56), (1.00, 0.08, 0.88), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed2_Wall_S_E", (3.50, 5.78, 1.5), (3.80, 0.08, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)

    add_box("Bed2_Door_Frame_L", (0.58, 5.74, 1.06), (0.05, 0.19, 2.12), mats["trim"], room=r, bevel=0.005)
    add_box("Bed2_Door_Frame_R", (1.62, 5.74, 1.06), (0.05, 0.19, 2.12), mats["trim"], room=r, bevel=0.005)
    add_box("Bed2_Door_Frame_T", (1.10, 5.74, 2.14), (1.09, 0.19, 0.06), mats["trim"], room=r, bevel=0.005)
    door = add_box("Bedroom2_Door_Leaf", (0.48, 6.26, 1.05), (0.045, 0.94, 2.09), mats["wood"], room=r, bevel=0.008, uv_scale=1.35, rotation=(0.0, 0.0, math.radians(12.0)))
    door["no_merge"] = True

    # East wall with garden window Y in [8.00, 9.90]
    add_box("Bed2_Wall_E_S", (5.48, 6.91, 1.5), (0.16, 2.18, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed2_Wall_E_N", (5.48, 10.74, 1.5), (0.16, 1.68, 3.0), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed2_Wall_E_Bot", (5.48, 8.95, 0.425), (0.16, 1.90, 0.85), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed2_Wall_E_Top", (5.48, 8.95, 2.69), (0.16, 1.90, 0.62), mats["wall"], room=r, bevel=0.0, uv_scale=0.40)
    add_box("Bed2_Win_Sill", (5.38, 8.95, 0.84), (0.16, 2.02, 0.05), mats["trim"], room=r, bevel=0.008)
    add_box("Bed2_Win_Mull_C", (5.46, 8.95, 1.615), (0.06, 0.05, 1.53), mats["trim"], room=r, bevel=0.005)
    glass = add_box("Bed2_Win_Glass", (5.48, 8.95, 1.615), (0.015, 1.88, 1.50), mats["glass"], room=r, bevel=0.0, bake=False)
    glass.visible_shadow = False

    add_cylinder("Bed2_Curtain_Rod", (5.20, 8.95, 2.52), 0.016, 2.48, mats["brass"], room=r, rotation=(math.radians(90), 0.0, 0.0), bake=False)
    for cname, cy in (("Bedroom2_Curtain_L", 10.02), ("Bedroom2_Curtain_R", 7.88)):
        c = add_pleated_curtain(cname, (5.20, cy, 1.38), 0.44, 2.26, 0.09, mats["curtain"], room=r, axis="Y", pleats=6, bake=True)
        c["no_merge"] = True

    # Queen Bed, Lamp, Wardrobe, Desk + Instanced Chair, Fan, AC, Framed Art
    add_box("Bed2_Rug", (2.15, 9.70, 0.008), (3.10, 2.50, 0.016), mats["rug_bed"], room=r, bevel=0.006)
    add_box("Bed2_Frame", (2.15, 10.42, 0.16), (1.82, 2.12, 0.24), mats["wood"], room=r, bevel=0.015, uv_scale=1.35)
    add_box("Bed2_Headboard", (2.15, 11.45, 0.62), (1.90, 0.09, 1.08), mats["wood"], room=r, bevel=0.02, uv_scale=1.35)
    add_box("Bed2_Mattress", (2.15, 10.42, 0.36), (1.72, 2.02, 0.22), mats["linen"], room=r, bevel=0.04)
    add_box("Bed2_Duvet", (2.15, 10.20, 0.40), (1.76, 1.48, 0.18), mats["duvet_navy"], room=r, bevel=0.045)
    add_box("Bed2_Pillow_L", (1.72, 11.14, 0.51), (0.64, 0.42, 0.14), mats["linen"], room=r, bevel=0.045)
    add_box("Bed2_Pillow_R", (2.58, 11.14, 0.51), (0.64, 0.42, 0.14), mats["linen"], room=r, bevel=0.045)

    add_box("Bed2_Nightstand_L", (0.92, 11.18, 0.27), (0.48, 0.46, 0.54), mats["wood"], room=r, bevel=0.014, uv_scale=1.35)
    add_box("Bed2_Nightstand_R", (3.38, 11.18, 0.27), (0.48, 0.46, 0.54), mats["wood"], room=r, bevel=0.014, uv_scale=1.35)

    lamp_root = bpy.data.objects.new("Bed2_Lamp", None)
    bpy.context.collection.objects.link(lamp_root)
    lamp_root.location = (0.92, 11.18, 0.54)
    lamp_root["room"] = r
    add_cylinder("Bed2_Lamp_Base", (0.0, 0.0, 0.02), 0.085, 0.04, mats["brass"], room=r, bake=False, parent=lamp_root)
    add_cylinder("Bed2_Lamp_Stem", (0.0, 0.0, 0.15), 0.016, 0.24, mats["brass"], room=r, bake=False, parent=lamp_root)
    add_cylinder("Bed2_Lamp_Bulb", (0.0, 0.0, 0.26), 0.036, 0.05, mats["lamp_bulb"], room=r, bake=False, parent=lamp_root)
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.16, radius2=0.10, depth=0.22, location=(0.0, 0.0, 0.28))
    shade2 = bpy.context.active_object
    shade2.name = "Bed2_Lamp_Shade"
    for p in shade2.data.polygons:
        p.use_smooth = True
    shade2.data.materials.append(mats["lamp_shade"])
    apply_box_uv(shade2, scale=1.0)
    shade2["room"] = r
    shade2["bake_lightmap"] = False
    shade2.parent = lamp_root

    add_box("Bed2_Wardrobe", (-0.32, 9.10, 1.08), (0.64, 1.65, 2.16), mats["wood"], room=r, bevel=0.016, uv_scale=1.35)
    add_box("Bed2_Desk_Top", (4.55, 6.40, 0.74), (1.35, 0.62, 0.045), mats["wood"], room=r, bevel=0.01, uv_scale=1.35)
    for lx, ly in ((3.94, 6.15), (5.16, 6.15), (3.94, 6.65), (5.16, 6.65)):
        add_box(f"Bed2_Desk_Leg_{lx:.1f}_{ly:.1f}", (lx, ly, 0.36), (0.05, 0.05, 0.72), mats["steel"], room=r, bevel=0.005)
    _place_instanced("Inst_Chair_Bed2_0", chair_mesh, (4.55, 7.05, 0.0), math.pi, "chair", r)
    _add_wall_art("Bed2_WallArt", (2.15, 11.46, 1.72), 1.08, 0.64, mats["art_bed2"], mats["wood"], r, normal_axis="Y", facing_sign=-1)

    add_ceiling_fan("Bed2_Fan", (2.35, 8.60, 3.00), r, mats["steel"], mats["wood"], mats["ceiling"], drop_z=2.62)
    _add_ac_unit("Bed2_AC", (0.15, 11.38, 2.40), 0.0, mats, r)
    _place_instanced("Inst_Downlight_Bed2_0", downlight_mesh, (0.35, 7.00, 2.99), 0.0, "downlight", r)
    _place_instanced("Inst_Downlight_Bed2_1", downlight_mesh, (4.20, 10.30, 2.99), 0.0, "downlight", r)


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

        win_lights = (
            ("WinBed1", (2.90, 0.60, 1.60), (0.0, math.radians(-90.0), 0.0), 1.6, 1.3),
            ("WinLiv", (-6.80, -2.92, 1.55), (math.radians(-90.0), 0.0, 0.0), 2.3, 1.4),
            ("WinKit", (-7.05, 11.42, 1.72), (math.radians(90.0), 0.0, 0.0), 1.6, 1.2),
            ("WinBath", (-2.75, 11.42, 1.80), (math.radians(90.0), 0.0, 0.0), 1.2, 0.95),
            ("WinBed2", (5.32, 8.95, 1.60), (0.0, math.radians(-90.0), 0.0), 1.7, 1.3),
            ("WinHall", (4.25, 3.22, 1.62), (math.radians(-90.0), 0.0, 0.0), 1.0, 1.2),
        )
        for tag, loc, rot, sx, sy in win_lights:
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

        bounce_centers = (
            ("Bed1", (0.1, 0.0, 2.85)),
            ("Liv", (-6.4, 0.0, 2.85)),
            ("Kit", (-7.1, 7.5, 2.85)),
            ("Hall", (0.2, 4.4, 2.85)),
            ("Bath", (-2.8, 8.6, 2.85)),
            ("Bed2", (2.3, 8.6, 2.85)),
        )
        for tag, loc in bounce_centers:
            b = bpy.data.lights.new(f"Day_Bounce_{tag}", type="AREA")
            b.size = 3.5
            b.energy = 26.0
            b.color = (0.98, 0.97, 0.95)
            b_obj = bpy.data.objects.new(f"Day_Bounce_{tag}", b)
            bpy.context.collection.objects.link(b_obj)
            b_obj.location = loc
            temp.append(b_obj)
    else:
        bg.inputs["Color"].default_value = (0.03, 0.05, 0.11, 1.0)
        bg.inputs["Strength"].default_value = 0.25

        for tag, loc, rot in (
            ("MoonBed1", (2.90, 0.60, 1.60), (0.0, math.radians(-90.0), 0.0)),
            ("MoonLiv", (-6.80, -2.92, 1.55), (math.radians(-90.0), 0.0, 0.0)),
            ("MoonKit", (-7.05, 11.42, 1.72), (math.radians(90.0), 0.0, 0.0)),
            ("MoonBed2", (5.32, 8.95, 1.60), (0.0, math.radians(-90.0), 0.0)),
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

        for tag, loc, power in (
            ("LampBed1", (-0.98, 2.18, 0.85), 34.0),
            ("LampLiv", (-8.50, -0.45, 1.56), 44.0),
            ("LampKit", (-6.88, 8.15, 2.02), 54.0),
            ("LampHall", (2.30, 4.40, 2.28), 38.0),
            ("LampBath", (-1.18, 8.20, 1.95), 32.0),
            ("LampBed2", (0.92, 11.18, 0.85), 34.0),
        ):
            pt = bpy.data.lights.new(f"Night_{tag}", type="POINT")
            pt.energy = power
            pt.shadow_soft_size = 0.18
            pt.color = (1.0, 0.76, 0.45)
            p_obj = bpy.data.objects.new(f"Night_{tag}", pt)
            bpy.context.collection.objects.link(p_obj)
            p_obj.location = loc
            temp.append(p_obj)

        for tag, loc in (
            ("Bed1", (0.1, 0.0, 2.80)),
            ("Liv", (-6.4, 0.0, 2.80)),
            ("Kit", (-7.1, 7.5, 2.80)),
            ("Hall", (0.2, 4.4, 2.80)),
            ("Bath", (-2.8, 8.6, 2.80)),
            ("Bed2", (2.3, 8.6, 2.80)),
        ):
            f = bpy.data.lights.new(f"Night_Fill_{tag}", type="AREA")
            f.size = 3.5
            f.energy = 8.5
            f.color = (0.35, 0.45, 0.68)
            f_obj = bpy.data.objects.new(f"Night_Fill_{tag}", f)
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
    chair_mesh = _make_chair_template(mats)
    stool_mesh = _make_stool_template(mats)
    dl_ring = add_cylinder("_dl_tpl", (0.0, 0.0, 0.0), 0.075, 0.02, mats["steel"], room="_tpl", vertices=16, bake=False)
    downlight_mesh = dl_ring.data
    bpy.data.objects.remove(dl_ring, do_unlink=True)

    build_shared_exterior(mats)
    build_bedroom_1(mats, downlight_mesh)
    build_living_room(mats, chair_mesh, downlight_mesh)
    build_kitchen(mats, stool_mesh, downlight_mesh)
    build_hallway(mats, downlight_mesh)
    build_bathroom(mats, downlight_mesh)
    build_bedroom_2(mats, chair_mesh, downlight_mesh)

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

    only_arg = ""
    if "--" in sys.argv:
        extra = sys.argv[sys.argv.index("--") + 1 :]
        if "--only" in extra:
            only_arg = extra[extra.index("--only") + 1]
    only_set = {s.strip() for s in only_arg.split(",") if s.strip()} if only_arg else None

    room_specs = [
        ("bedroom_1", "Bedroom1", "bedroom_1.glb", "lm_bedroom_day.png", "lm_bedroom_night.png"),
        ("living_room", "LivingRoom", "living_room.glb", "lm_living_day.png", "lm_living_night.png"),
        ("kitchen", "Kitchen", "kitchen.glb", "lm_kitchen_day.png", "lm_kitchen_night.png"),
        ("hallway", "Hallway", "hallway.glb", "lm_hallway_day.png", "lm_hallway_night.png"),
        ("bathroom", "Bathroom", "bathroom.glb", "lm_bathroom_day.png", "lm_bathroom_night.png"),
        ("bedroom_2", "Bedroom2", "bedroom_2.glb", "lm_bedroom2_day.png", "lm_bedroom2_night.png"),
    ]

    report_path = PERF_OUT / "bake_house_report.json"
    prev_report = json.loads(report_path.read_text(encoding="utf-8")) if (only_set and report_path.exists()) else {}
    bake_seconds: dict[str, float] = dict(prev_report.get("bake_seconds", {}))
    glb_sizes: dict[str, int] = dict(prev_report.get("glb_sizes_bytes", {}))
    node_counts: dict[str, int] = dict(prev_report.get("merged_node_counts", {}))

    for room_tag, prefix, glb_name, day_png, night_png in room_specs:
        if only_set and room_tag not in only_set:
            continue
        objs = [o for o in bpy.data.objects if o.get("room") == room_tag]
        day_p = BAKED_OUT / day_png
        night_p = BAKED_OUT / night_png
        d_s, n_s = pack_lightmap_and_bake(objs, day_p, night_p, lights_cb, bake_res=HOUSE_BAKE_RES)
        bake_seconds[f"{room_tag}_day"] = round(d_s, 2)
        bake_seconds[f"{room_tag}_night"] = round(n_s, 2)

        final_objs = merge_static_by_material(prefix, objs)
        node_counts[room_tag] = len(final_objs)
        glb_sizes[room_tag] = export_selected_glb(final_objs, ASSETS_OUT / glb_name, draco=True, img_fmt="JPEG")

    if not only_set or "exterior" in only_set:
        ext_objs = [o for o in bpy.data.objects if o.get("room") == "exterior"]
        node_counts["exterior"] = len(ext_objs)
        glb_sizes["shared_exterior"] = export_selected_glb(ext_objs, ASSETS_OUT / "shared_exterior.glb", draco=True, img_fmt="JPEG")
    avatar_bytes = (ASSETS_OUT / "avatar.glb").stat().st_size if (ASSETS_OUT / "avatar.glb").exists() else 0
    glb_sizes["avatar"] = avatar_bytes

    lightmap_bytes = sum((BAKED_OUT / day_p).stat().st_size + (BAKED_OUT / night_p).stat().st_size for _, _, _, day_p, night_p in room_specs if (BAKED_OUT / day_p).exists())
    total_glb_bytes = sum(glb_sizes.values())
    total_with_lightmaps_bytes = total_glb_bytes + lightmap_bytes + hdri_dst.stat().st_size
    bake_seconds["total"] = round(sum(v for k, v in bake_seconds.items() if k != "total"), 2)

    report = {
        "step": "3b_full_house_6_rooms",
        "blender_version": bpy.app.version_string,
        "cycles_device": "CPU (13th Gen Intel Core i5-1335U)",
        "floor_area_net_m2": 185.6,
        "texture_tiers": {
            "main_surfaces_px": MAIN_TEX_RES,
            "small_props_px": PROP_TEX_RES,
            "lightmaps_px": HOUSE_BAKE_RES,
            "glb_image_format": "JPEG (quality 84; KTX2 skipped)",
        },
        "bake_samples": BAKE_SAMPLES,
        "bake_seconds": bake_seconds,
        "glb_sizes_bytes": glb_sizes,
        "lightmaps_total_bytes": lightmap_bytes,
        "hdri_bytes": hdri_dst.stat().st_size,
        "total_glbs_bytes": total_glb_bytes,
        "total_house_assets_bytes": total_with_lightmaps_bytes,
        "budget_limit_bytes": 80 * 1024 * 1024,
        "merged_node_counts": node_counts,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("FULL_HOUSE_REPORT:", json.dumps(report))


if __name__ == "__main__":
    main()
