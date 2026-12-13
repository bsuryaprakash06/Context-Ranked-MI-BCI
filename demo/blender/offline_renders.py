"""Offline Cycles 1080p stills (4 per main room, resumable) & Eevee 720p walkthrough renderer."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

BLENDER_DIR = Path(__file__).resolve().parent
DEMO_ROOT = BLENDER_DIR.parent
sys.path.insert(0, str(BLENDER_DIR))

from build_house import (
    ASSETS_OUT,
    ASSETS_SRC,
    _make_chair_template,
    _make_stool_template,
    _setup_mats,
    _setup_world_and_lights,
    build_bathroom,
    build_bedroom_1,
    build_bedroom_2,
    build_hallway,
    build_kitchen,
    build_living_room,
    build_shared_exterior,
)
from scene_utils import add_cylinder, clear_scene

RENDERS_DIR = DEMO_ROOT / "renders"
STILLS_DIR = RENDERS_DIR / "cycles_stills"
STILLS_HQ_DIR = RENDERS_DIR / "cycles_stills_hq"
VIDEO_FRAMES_DIR = RENDERS_DIR / "walkthrough_frames"
VIDEO_OUT = RENDERS_DIR / "walkthrough_720p.mp4"
WATERMARK_DIR = RENDERS_DIR / "_watermarks"
REPORT_PATH = DEMO_ROOT / "perf" / "offline_render_report.json"

BANNER_TEXT = "Simulated decoder and households. Not a real BCI. No patient data."
CYCLES_SAMPLES = 16
CYCLES_HQ_SAMPLES = 96
EEVEE_SAMPLES = 4

HQ_STILL_NAMES: tuple[str, ...] = (
    "bedroom1_01_overview_day.png",
    "living_03_cinema_night.png",
    "kitchen_01_overview_day.png",
    "bedroom2_03_bedside_night.png",
)

# 4 stills per main room (16 total): (filename, room_key, lighting_mode, cam_pos, cam_target, lens_mm, tv_on)
STILL_SPECS: list[tuple[str, str, str, tuple[float, float, float], tuple[float, float, float], float, bool]] = [
    # Bedroom 1
    ("bedroom1_01_overview_day.png", "bedroom_1", "day", (-2.40, -1.15, 1.84), (0.45, 0.70, 1.25), 20.0, False),
    ("bedroom1_02_desk_window_day.png", "bedroom_1", "day", (-1.35, 1.95, 1.72), (1.65, -1.80, 1.15), 22.0, False),
    ("bedroom1_03_bedside_night.png", "bedroom_1", "night", (2.35, -1.90, 1.65), (-0.25, 1.15, 1.12), 21.0, False),
    ("bedroom1_04_reverse_night.png", "bedroom_1", "night", (2.45, 1.80, 1.82), (-1.15, -0.55, 1.18), 20.0, False),
    # Living Room
    ("living_01_lounge_day.png", "living_room", "day", (-3.25, -0.35, 1.90), (-7.80, 0.65, 1.25), 20.0, False),
    ("living_02_sofa_window_day.png", "living_room", "day", (-8.85, 2.50, 1.72), (-6.30, -1.50, 1.05), 21.0, False),
    ("living_03_cinema_night.png", "living_room", "night", (-8.65, -2.35, 1.68), (-6.40, 2.40, 1.28), 21.0, True),
    ("living_04_archway_night.png", "living_room", "night", (-8.80, 0.15, 1.80), (-4.20, 1.40, 1.22), 20.0, True),
    # Kitchen
    ("kitchen_01_overview_day.png", "kitchen", "day", (-5.38, 3.48, 1.88), (-7.35, 8.50, 1.30), 20.0, False),
    ("kitchen_02_island_north_day.png", "kitchen", "day", (-5.40, 10.95, 1.78), (-7.45, 6.80, 1.15), 21.0, False),
    ("kitchen_03_pendant_night.png", "kitchen", "night", (-8.25, 4.10, 1.70), (-6.80, 9.20, 1.32), 21.0, False),
    ("kitchen_04_barstools_night.png", "kitchen", "night", (-8.35, 7.60, 1.65), (-5.80, 9.40, 1.22), 22.0, False),
    # Bedroom 2
    ("bedroom2_01_overview_day.png", "bedroom_2", "day", (1.10, 6.35, 1.88), (2.75, 9.35, 1.28), 20.0, False),
    ("bedroom2_02_desk_corner_day.png", "bedroom_2", "day", (0.05, 11.00, 1.75), (3.55, 7.15, 1.15), 21.0, False),
    ("bedroom2_03_bedside_night.png", "bedroom_2", "night", (4.85, 6.35, 1.65), (1.65, 10.55, 1.15), 21.0, False),
    ("bedroom2_04_reverse_night.png", "bedroom_2", "night", (4.90, 11.00, 1.80), (1.10, 6.80, 1.22), 20.0, False),
]

# Smooth doorway-safe walkthrough waypoints (Blender X, Y, Z) -> look_target (X, Y, Z)
WALKTHROUGH_WAYPOINTS: list[tuple[float, tuple[float, float, float], tuple[float, float, float]]] = [
    (0.00, (4.10, 4.40, 1.60), (-0.50, 4.40, 1.32)),   # Hallway East start looking West
    (0.10, (1.20, 4.50, 1.60), (1.15, 6.50, 1.30)),    # Approach Bedroom 2 doorway
    (0.20, (1.15, 7.50, 1.62), (2.30, 9.80, 1.15)),    # Enter Bedroom 2 viewing bed/lamp/fan
    (0.32, (1.10, 5.75, 1.60), (-1.20, 4.40, 1.32)),   # Exit Bedroom 2 into Hallway West
    (0.42, (-2.85, 4.65, 1.60), (-3.15, 8.20, 1.18)),  # Pass Bathroom doorway glancing in
    (0.50, (-4.92, 4.30, 1.60), (-6.85, 7.60, 1.25)),  # Enter Kitchen doorway
    (0.62, (-5.65, 6.75, 1.62), (-7.20, 9.60, 1.22)),  # Kitchen island & barstools walkway
    (0.72, (-4.92, 4.25, 1.58), (-4.00, 2.20, 1.28)),  # Return via Hallway toward Living Arch
    (0.84, (-4.25, 0.65, 1.60), (-7.10, 0.20, 1.18)),  # Living Room sofa, TV, floor lamp
    (0.92, (-2.90, 0.85, 1.58), (-0.50, 0.40, 1.20)),  # Through Bedroom 1 doorway
    (1.00, (-1.45, -0.75, 1.60), (0.35, 1.10, 1.15)),  # Settle in Bedroom 1 overview
]


def _catmull_rom(p0: Vector, p1: Vector, p2: Vector, p3: Vector, t: float) -> Vector:
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def _eval_walkthrough_pose(u: float) -> tuple[Vector, Vector]:
    u = max(0.0, min(1.0, u))
    pts = WALKTHROUGH_WAYPOINTS
    idx = 0
    while idx < len(pts) - 2 and u > pts[idx + 1][0]:
        idx += 1
    u0, p_start, l_start = pts[idx]
    u1, p_end, l_end = pts[idx + 1]
    seg_t = 0.0 if u1 <= u0 else (u - u0) / (u1 - u0)

    i_m1 = max(0, idx - 1)
    i_p2 = min(len(pts) - 1, idx + 2)
    pos = _catmull_rom(Vector(pts[i_m1][1]), Vector(p_start), Vector(p_end), Vector(pts[i_p2][1]), seg_t)
    look = _catmull_rom(Vector(pts[i_m1][2]), Vector(l_start), Vector(l_end), Vector(pts[i_p2][2]), seg_t)
    return pos, look


def _aim_camera(cam_obj: bpy.types.Object, pos: tuple[float, float, float] | Vector, target: tuple[float, float, float] | Vector, lens_mm: float = 24.0) -> None:
    p = Vector(pos)
    t = Vector(target)
    cam_obj.location = p
    cam_obj.data.lens = lens_mm
    direction = (t - p).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _install_watermark_compositor(scene: bpy.types.Scene, watermark_png: Path) -> None:
    """Burn SIMULATION + mandatory banner overlay directly inside Blender 5.1 compositor."""
    scene.render.use_compositing = True
    ng = bpy.data.node_groups.get("BCI_Watermark_Comp")
    if ng is not None:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new("BCI_Watermark_Comp", "CompositorNodeTree")
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    scene.compositing_node_group = ng

    rl = ng.nodes.new("CompositorNodeRLayers")
    im = ng.nodes.new("CompositorNodeImage")
    img_data = bpy.data.images.load(str(watermark_png), check_existing=True)
    img_data.colorspace_settings.name = "sRGB"
    im.image = img_data

    ao = ng.nodes.new("CompositorNodeAlphaOver")
    ao.inputs["Straight Alpha"].default_value = True
    ao.inputs["Factor"].default_value = 1.0

    out = ng.nodes.new("NodeGroupOutput")
    ng.links.new(rl.outputs["Image"], ao.inputs["Background"])
    ng.links.new(im.outputs["Image"], ao.inputs["Foreground"])
    ng.links.new(ao.outputs["Image"], out.inputs["Image"])


def _set_fixture_state(mats: dict[str, bpy.types.Material], *, lights_on: bool, tv_on: bool, fan_angle: float = 0.0, ac_angle: float = 0.0) -> None:
    mats["lamp_shade"].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 1.25 if lights_on else 0.0
    mats["lamp_bulb"].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 3.8 if lights_on else 0.0
    tv_bsdf = mats["tv_screen"].node_tree.nodes["Principled BSDF"]
    tv_bsdf.inputs["Emission Color"].default_value = (0.22, 0.46, 0.76, 1.0)
    tv_bsdf.inputs["Emission Strength"].default_value = 1.65 if tv_on else 0.0
    mats["ac_led"].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 1.8
    for obj in bpy.data.objects:
        if obj.name.endswith("_Rotor"):
            obj.rotation_euler.z = fan_angle
        elif obj.name.endswith("_Louvre"):
            obj.rotation_euler.x = ac_angle


def _build_full_offline_scene() -> tuple[dict[str, bpy.types.Material], bpy.types.Object, Path]:
    clear_scene()
    hdri_src = ASSETS_SRC / "small_empty_room_3" / "small_empty_room_3_1k.hdr"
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

    cam_data = bpy.data.cameras.new("OfflineCam")
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new("OfflineCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    return mats, cam_obj, hdri_src


def _remove_objects(objs: list[bpy.types.Object]) -> None:
    for obj in objs:
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0 and isinstance(data, bpy.types.Light):
            bpy.data.lights.remove(data)


def _load_or_init_report() -> dict[str, Any]:
    if REPORT_PATH.exists():
        try:
            return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "step": "5_offline_renders",
        "banner_text": BANNER_TEXT,
        "watermark_text": "SIMULATION",
        "stills": {"engine": "CYCLES", "denoiser": "OPENIMAGEDENOISE", "resolution": "1920x1080", "samples": CYCLES_SAMPLES, "items": {}},
        "video": {"engine": "BLENDER_EEVEE", "resolution": "1280x720", "taa_samples": EEVEE_SAMPLES},
    }


def _save_report(report: dict[str, Any]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


def render_cycles_stills(
    mats: dict[str, bpy.types.Material],
    cam_obj: bpy.types.Object,
    hdri_src: Path,
    *,
    time_budget_s: float,
    max_stills: int | None,
    hq_only: bool = False,
    samples: int | None = None,
) -> dict[str, Any]:
    target_dir = STILLS_HQ_DIR if hq_only else STILLS_DIR
    report_key = "stills_hq" if hq_only else "stills"
    n_samples = int(samples if samples is not None else (CYCLES_HQ_SAMPLES if hq_only else CYCLES_SAMPLES))
    specs = [s for s in STILL_SPECS if s[0] in HQ_STILL_NAMES] if hq_only else STILL_SPECS

    target_dir.mkdir(parents=True, exist_ok=True)
    wm_1080 = WATERMARK_DIR / "wm_1920x1080.png"
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = n_samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03 if hq_only else 0.05
    scene.cycles.sample_clamp_direct = 6.0
    scene.cycles.sample_clamp_indirect = 3.0
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.render.use_sequencer = False
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    _install_watermark_compositor(scene, wm_1080)

    report = _load_or_init_report()
    if report_key not in report:
        report[report_key] = {
            "engine": "CYCLES",
            "denoiser": "OPENIMAGEDENOISE",
            "resolution": "1920x1080",
            "samples": n_samples,
            "items": {},
        }
    stills_log: dict[str, Any] = dict(report[report_key].get("items", {}))

    t_budget_start = time.perf_counter()
    rendered_now = 0
    skipped = 0
    stopped_on_budget = False

    for lighting_mode in ("day", "night"):
        batch = [s for s in specs if s[2] == lighting_mode]
        pending = [s for s in batch if not ((target_dir / s[0]).exists() and (target_dir / s[0]).stat().st_size > 10_000)]
        if not pending:
            skipped += len(batch)
            continue

        temp_lights = _setup_world_and_lights(lighting_mode, hdri_src)
        for l_obj in temp_lights:
            l_obj.visible_camera = False
            l_obj.visible_transmission = False
        try:
            for fname, room_key, mode, pos, target, lens_mm, tv_on in batch:
                out_png = target_dir / fname
                if out_png.exists() and out_png.stat().st_size > 10_000:
                    skipped += 1
                    continue
                if max_stills is not None and rendered_now >= max_stills:
                    break
                if (time.perf_counter() - t_budget_start) >= time_budget_s:
                    stopped_on_budget = True
                    break

                _set_fixture_state(mats, lights_on=(mode == "night"), tv_on=tv_on, fan_angle=0.45, ac_angle=-0.28)
                _aim_camera(cam_obj, pos, target, lens_mm=lens_mm)
                scene.render.filepath = str(out_png)

                ts0 = time.perf_counter()
                bpy.ops.render.render(write_still=True)
                dt_s = round(time.perf_counter() - ts0, 2)

                stills_log[fname] = {
                    "room": room_key,
                    "lighting": mode,
                    "samples": n_samples,
                    "render_seconds": dt_s,
                    "size_bytes": out_png.stat().st_size,
                    "path": out_png.relative_to(DEMO_ROOT).as_posix(),
                }
                rendered_now += 1
                report[report_key]["samples"] = n_samples
                report[report_key]["items"] = stills_log
                report[report_key]["time_budget_seconds"] = time_budget_s
                report[report_key]["total_render_seconds"] = round(sum(v["render_seconds"] for v in stills_log.values()), 2)
                report[report_key]["completed_count"] = len(stills_log)
                report[report_key]["target_count"] = len(specs)
                _save_report(report)
                print(f"STILL_DONE ({report_key} {n_samples}spp) {fname}: {dt_s}s ({out_png.stat().st_size} B)")
        finally:
            _remove_objects(temp_lights)

        if stopped_on_budget or (max_stills is not None and rendered_now >= max_stills):
            break

    return report[report_key]


def render_eevee_walkthrough(
    mats: dict[str, bpy.types.Material],
    cam_obj: bpy.types.Object,
    hdri_src: Path,
    *,
    duration_s: float,
    fps: int,
    width: int,
    height: int,
    time_budget_s: float,
    max_frames: int | None,
    report_key: str = "video_30fps",
) -> dict[str, Any]:
    frames_dir = RENDERS_DIR / f"walkthrough_frames_{fps}fps_{height}p"
    video_out = RENDERS_DIR / f"walkthrough_{height}p_{fps}fps.mp4"
    frames_dir.mkdir(parents=True, exist_ok=True)
    wm_name = "wm_1920x1080.png" if width >= 1920 else "wm_1280x720.png"
    wm_png = WATERMARK_DIR / wm_name
    total_frames = int(round(duration_s * fps))

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = EEVEE_SAMPLES
    scene.render.use_sequencer = False
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    _install_watermark_compositor(scene, wm_png)

    # Daylight walkthrough with subtle evening pendant/TV glow so devices read cleanly
    temp_lights = _setup_world_and_lights("day", hdri_src)
    for l_obj in temp_lights:
        l_obj.visible_camera = False
        l_obj.visible_transmission = False
    report = _load_or_init_report()

    t_start = time.perf_counter()
    rendered_now = 0
    existing_before = 0
    stopped_on_budget = False

    try:
        for f_idx in range(total_frames):
            frame_path = frames_dir / f"frame_{f_idx + 1:04d}.png"
            if frame_path.exists() and frame_path.stat().st_size > 8_000:
                existing_before += 1
                continue
            if max_frames is not None and rendered_now >= max_frames:
                break
            if (time.perf_counter() - t_start) >= time_budget_s:
                stopped_on_budget = True
                break

            u = f_idx / max(1, total_frames - 1)
            t_sec = f_idx / float(fps)
            pos, target = _eval_walkthrough_pose(u)
            _set_fixture_state(
                mats,
                lights_on=True,
                tv_on=True,
                fan_angle=t_sec * 3.2,
                ac_angle=-0.34 + 0.16 * math.sin(t_sec * 2.0),
            )
            _aim_camera(cam_obj, pos, target, lens_mm=22.0)
            scene.render.filepath = str(frame_path)
            bpy.ops.render.render(write_still=True)
            rendered_now += 1
            if rendered_now == 1 or rendered_now % 45 == 0:
                elapsed = round(time.perf_counter() - t_start, 2)
                print(f"VIDEO_FRAME ({width}x{height}@{fps}fps) {f_idx + 1}/{total_frames} (elapsed {elapsed}s)")
    finally:
        _remove_objects(temp_lights)

    frame_render_s = round(time.perf_counter() - t_start, 2)
    frames_ready = sum(1 for i in range(total_frames) if (frames_dir / f"frame_{i + 1:04d}.png").exists())

    encode_s = 0.0
    if frames_ready == total_frames:
        t_enc = time.perf_counter()
        scene.sequence_editor_clear()
        scene.sequence_editor_create()
        first_frame = frames_dir / "frame_0001.png"
        strip = scene.sequence_editor.strips.new_image(
            name="WalkthroughFrames",
            filepath=str(first_frame),
            channel=1,
            frame_start=1,
        )
        for i in range(1, total_frames):
            strip.elements.append(f"frame_{i + 1:04d}.png")
        scene.frame_start = 1
        scene.frame_end = total_frames
        scene.render.use_compositing = False
        scene.render.use_sequencer = True
        scene.render.image_settings.media_type = "VIDEO"
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
        scene.render.ffmpeg.ffmpeg_preset = "GOOD"
        scene.render.filepath = str(video_out)
        bpy.ops.render.render(animation=True)
        encode_s = round(time.perf_counter() - t_enc, 2)

    prev_frame_s = float(report.get(report_key, {}).get("frame_render_seconds_accum", 0.0))
    report[report_key] = {
        "engine": "BLENDER_EEVEE",
        "resolution": f"{width}x{height}",
        "fps": fps,
        "duration_seconds": duration_s,
        "total_frames": total_frames,
        "frames_completed": frames_ready,
        "taa_samples": EEVEE_SAMPLES,
        "time_budget_seconds": time_budget_s,
        "stopped_on_budget": stopped_on_budget,
        "frame_render_seconds_last_run": frame_render_s,
        "frame_render_seconds_accum": round(prev_frame_s + frame_render_s, 2),
        "encode_seconds": encode_s,
        "video_path": video_out.relative_to(DEMO_ROOT).as_posix() if video_out.exists() else None,
        "video_size_bytes": video_out.stat().st_size if video_out.exists() else 0,
    }
    _save_report(report)
    return report[report_key]


def main() -> None:
    extra = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []

    def _arg_val(flag: str, default: str | None = None) -> str | None:
        if flag in extra:
            return extra[extra.index(flag) + 1]
        return default

    mode = _arg_val("--mode", "all")
    stills_budget = float(_arg_val("--time-budget", "900"))
    video_budget = float(_arg_val("--video-time-budget", "900"))
    max_stills = int(_arg_val("--max-stills")) if _arg_val("--max-stills") is not None else None
    max_frames = int(_arg_val("--max-frames")) if _arg_val("--max-frames") is not None else None
    duration_s = float(_arg_val("--duration", "24.0"))
    fps = int(_arg_val("--fps", "30"))
    width = int(_arg_val("--width", "1280"))
    height = int(_arg_val("--height", "720"))
    hq_samples = int(_arg_val("--hq-samples", str(CYCLES_HQ_SAMPLES)))

    mats, cam_obj, hdri_src = _build_full_offline_scene()
    if mode in ("stills", "all"):
        render_cycles_stills(mats, cam_obj, hdri_src, time_budget_s=stills_budget, max_stills=max_stills, hq_only=False)
    if mode in ("hq-stills", "step6-all"):
        render_cycles_stills(
            mats,
            cam_obj,
            hdri_src,
            time_budget_s=stills_budget,
            max_stills=max_stills,
            hq_only=True,
            samples=hq_samples,
        )
    if mode in ("video", "all", "step6-all"):
        render_eevee_walkthrough(
            mats,
            cam_obj,
            hdri_src,
            duration_s=duration_s,
            fps=fps,
            width=width,
            height=height,
            time_budget_s=video_budget,
            max_frames=max_frames,
            report_key=f"video_{fps}fps_{height}p",
        )


if __name__ == "__main__":
    main()
