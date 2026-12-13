"""Combine Kenney CC0 character-medium + Idle/Walk clips into one self-contained avatar.glb."""

from __future__ import annotations

import os
from pathlib import Path

import bpy

DEMO_ROOT = Path(__file__).resolve().parents[1]
KENNEY_DIR = DEMO_ROOT / "assets_src" / "kenney_animated_characters_1" / "extracted"
OUT_DIR = DEMO_ROOT / "frontend" / "public" / "assets"
OUT_GLB = OUT_DIR / "avatar.glb"


def build_avatar() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = KENNEY_DIR / "Models" / "GLB format" / "character-medium.glb"
    idle_path = KENNEY_DIR / "Animations" / "GLB format" / "idle.glb"
    walk_path = KENNEY_DIR / "Animations" / "GLB format" / "walk.glb"
    skin_path = KENNEY_DIR / "Skins" / "skater-masculine.png"

    bpy.ops.import_scene.gltf(filepath=str(model_path))
    hero_arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    hero_mesh = next(o for o in bpy.data.objects if o.type == "MESH" and o.parent == hero_arm)

    # Remove unused bone-shape helper mesh imported from Kenney GLB
    for o in list(bpy.data.objects):
        if o not in (hero_arm, hero_mesh):
            bpy.data.objects.remove(o, do_unlink=True)

    # Scale from Kenney ~3.76 m base height down to ~1.71 m human height
    scale_factor = 0.455
    hero_arm.scale = (scale_factor, scale_factor, scale_factor)

    # Bind crisp casual CC0 skin texture onto material
    mat = hero_mesh.data.materials[0]
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.72
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(str(skin_path))
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # Import Idle and Walk clips cleanly without leaving extra armatures
    imported_clips: dict[str, bpy.types.Action] = {}
    for clip_name, clip_path in (("Idle", idle_path), ("Walk", walk_path)):
        before_objs = set(bpy.data.objects)
        before_actions = set(bpy.data.actions)
        bpy.ops.import_scene.gltf(filepath=str(clip_path))
        new_objs = set(bpy.data.objects) - before_objs
        new_actions = list(set(bpy.data.actions) - before_actions)
        for obj in new_objs:
            bpy.data.objects.remove(obj, do_unlink=True)
        # Pick longest non-zero frame-range action matching clip
        best_act = max(new_actions, key=lambda a: a.frame_range[1] - a.frame_range[0])
        best_act.name = clip_name
        imported_clips[clip_name] = best_act

    # Remove initial pose action and bind Idle/Walk NLA strips onto hero_arm
    if hero_arm.animation_data is None:
        hero_arm.animation_data_create()
    hero_arm.animation_data.action = None
    for clip_name in ("Idle", "Walk"):
        act = imported_clips[clip_name]
        track = hero_arm.animation_data.nla_tracks.new()
        track.name = clip_name
        strip = track.strips.new(clip_name, int(act.frame_range[0]), act)
        strip.name = clip_name
        track.mute = clip_name != "Idle"

    for act in list(bpy.data.actions):
        if act.name not in ("Idle", "Walk"):
            bpy.data.actions.remove(act, do_unlink=True)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=str(OUT_GLB),
        export_format="GLB",
        export_animations=True,
        export_nla_strips=True,
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,
    )
    size_kb = OUT_GLB.stat().st_size / 1024.0
    print(f"AVATAR_EXPORTED: {OUT_GLB} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    build_avatar()
