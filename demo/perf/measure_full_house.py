"""Measure full 6-room 185.6 m2 WebGL performance, VRAM/tex-tier effect, culling, UI modes & screenshots."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

DEMO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DEMO_ROOT.parent
SHOT_DIR = DEMO_ROOT / "screenshots"
PERF_OUT = DEMO_ROOT / "perf" / "step3b_full_house_perf.json"
BAKE_REPORT = DEMO_ROOT / "perf" / "bake_house_report.json"

BANNER_TEXT = "Simulated decoder and households. Not a real BCI. No patient data."
PORT = 8014
BASE_URL = f"http://127.0.0.1:{PORT}"


def _read_power_scheme() -> str:
    try:
        out = subprocess.check_output(["powercfg", "/getactivescheme"], text=True, timeout=3)
        return out.strip()
    except Exception as exc:
        return f"unknown ({exc})"


def _wait_for_server(url: str, timeout_s: float = 25.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"Server at {url} did not become ready within {timeout_s}s")


def _open_and_wait_ready(context, query: str) -> tuple:
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
    page.on("console", lambda msg: errors.append(f"console.{msg.type}: {msg.text}") if msg.type == "error" else None)

    t0 = time.perf_counter()
    page.goto(f"{BASE_URL}/{query}", wait_until="domcontentloaded")
    page.wait_for_selector("#loading-overlay.hidden", state="attached", timeout=45000)
    nav_to_ready_ms = (time.perf_counter() - t0) * 1000.0
    page.wait_for_timeout(1200)
    return page, nav_to_ready_ms, errors


def _run_multiroom_walk(page, duration_s: float = 10.8) -> dict:
    """Exercise 10.8s continuous walking across 4 rooms + device animations without CDP polling interference."""
    page.evaluate(
        """() => {
            const c = window.__DEMO_CTRL__;
            c.setFixedCamera(null);
            c.placeAvatar(-0.90, 0.25, Math.PI * 0.72);
            for (const rk of ['bedroom_1', 'living_room', 'kitchen', 'hallway', 'bedroom_2']) {
                c.setRoomLampOn(rk, true);
                if (c.deviceState[rk]) {
                    c.deviceState[rk].fanOn = true;
                    c.deviceState[rk].acOn = true;
                }
            }
            c.setTvOn(true);
            c.setDoorLocked(false);
            c.resetPerfSamples();
            window.__WALK_TRACK__ = { rooms: [], maxCulled: {} };
        }"""
    )

    waypoints = [
        (0.0, (-4.10, -1.20)),   # Bedroom 1 -> Living Room
        (2.4, (-4.15, -4.35)),   # Living Room -> Hallway
        (4.6, (-5.80, -9.20)),   # Hallway -> deep Kitchen
        (7.8, (2.20, -4.40)),    # Kitchen -> Hallway East foyer
    ]
    page.evaluate(
        """() => {
            if (window.__WALK_TIMER__) clearInterval(window.__WALK_TIMER__);
            window.__WALK_TIMER__ = setInterval(() => {
                const c = window.__DEMO_CTRL__;
                const tr = window.__WALK_TRACK__;
                if (!tr.rooms.includes(c.currentRoom)) tr.rooms.push(c.currentRoom);
                tr.maxCulled[c.currentRoom] = Math.max(tr.maxCulled[c.currentRoom] || 0, c.culledRoomsCount);
            }, 250);
        }"""
    )

    t_start = time.perf_counter()
    for t_offset, (wx, wz) in waypoints:
        rem = t_offset - (time.perf_counter() - t_start)
        if rem > 0:
            page.wait_for_timeout(int(rem * 1000))
        page.evaluate(f"() => window.__DEMO_CTRL__.walkToPoint({wx}, {wz})")

    rem_end = duration_s - (time.perf_counter() - t_start)
    if rem_end > 0:
        page.wait_for_timeout(int(rem_end * 1000))

    elapsed_actual = round(time.perf_counter() - t_start, 2)
    result = page.evaluate(
        """() => {
            clearInterval(window.__WALK_TIMER__);
            const m = window.__DEMO_CTRL__.getPerfMetrics();
            const tr = window.__WALK_TRACK__;
            return { metrics: m, rooms: tr.rooms, maxCulled: tr.maxCulled };
        }"""
    )
    metrics = result["metrics"]
    metrics["walkDurationS"] = elapsed_actual
    metrics["roomsVisited"] = result["rooms"]
    metrics["maxCulledPerVisitedRoom"] = result["maxCulled"]
    return metrics


def _test_ui_and_collision(page) -> dict:
    """Verify collapsible HUD, presentation mode + permanent banner, Bathroom no-device rule, and walls."""
    # 1. Collapsible HUD toggle
    page.click("#btn-collapse-hud")
    collapsed_ok = page.evaluate("() => document.getElementById('control-panel').classList.contains('collapsed')")
    page.click("#btn-collapse-hud")

    # 2. Presentation mode hides controls & perf overlay while keeping disclaimer banner visible
    page.click("#btn-presentation")
    pres_state = page.evaluate(
        """() => {
            const banner = document.getElementById('simulation-banner');
            const panel = document.getElementById('control-panel');
            const perf = document.getElementById('perf-overlay');
            return {
                hasClass: document.body.classList.contains('presentation-mode'),
                bannerVisible: banner.getBoundingClientRect().height > 20,
                bannerTextOk: banner.innerText.includes('Simulated decoder and households. Not a real BCI. No patient data.'),
                panelHidden: getComputedStyle(panel).display === 'none',
                perfHidden: getComputedStyle(perf).display === 'none',
            };
        }"""
    )
    page.click("#btn-exit-presentation")

    # 3. Bathroom no-device cue preservation + hallway cue
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(1.0, -4.40)")
    page.wait_for_timeout(150)
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(-2.4, -8.4)")
    page.wait_for_timeout(180)
    bath_state = page.evaluate(
        """() => ({
            roomLabel: document.getElementById('room-label').textContent,
            noDevicesVisible: !document.getElementById('no-devices-notice').classList.contains('hidden'),
            activeCue: window.__DEMO_CTRL__.getActiveRoomInfo().cueRoom,
            culledInBath: window.__DEMO_CTRL__.culledRoomsCount,
        })"""
    )

    # 4. Wall collision checks (Bed1/Liv wall away from doorway, Kit/Bath solid wall)
    wall_1 = page.evaluate(
        """() => {
            const c = window.__DEMO_CTRL__;
            c.placeAvatar(-2.90, 1.40);
            return { x: c.avatarPos.x, z: c.avatarPos.z };
        }"""
    )
    wall_2 = page.evaluate(
        """() => {
            const c = window.__DEMO_CTRL__;
            c.placeAvatar(-4.92, -8.20);
            return { x: c.avatarPos.x, z: c.avatarPos.z };
        }"""
    )
    return {
        "hudCollapsedOk": collapsed_ok,
        "presentationMode": pres_state,
        "bathroomRule": bath_state,
        "wallClampBed1Liv": wall_1,
        "wallClampKitBath": wall_2,
        "collisionPassed": wall_1["x"] > -2.90 and (wall_2["x"] <= -5.20 or wall_2["x"] >= -4.58),
    }


def _capture_all_room_screenshots(page) -> dict[str, int]:
    """Capture 1080p Balanced Day & Night shots across all 6 rooms + presentation view, recording culled rooms per shot."""
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    culled_by_room: dict[str, int] = {}

    day_shots = [
        ("bedroom_overview", "bedroom_day_balanced.png", "bedroom_1"),
        ("living_overview", "living_day_balanced.png", "living_room"),
        ("kitchen_overview", "kitchen_day_balanced.png", "kitchen"),
        ("hallway_overview", "hallway_day_balanced.png", "hallway"),
        ("bathroom_overview", "bathroom_day_balanced.png", "bathroom"),
        ("bedroom2_overview", "bedroom2_day_balanced.png", "bedroom_2"),
    ]
    for cam_name, fname, rkey in day_shots:
        page.evaluate(
            f"""() => {{
                const c = window.__DEMO_CTRL__;
                c.setFixedCamera('{cam_name}');
                document.getElementById('btn-day').click();
                if (!c.tvOn) document.getElementById('btn-tv').click();
                if (!c.fanOn) document.getElementById('btn-fan').click();
                c.setDoorLocked(true);
            }}"""
        )
        page.wait_for_timeout(450)
        culled_by_room[rkey] = page.evaluate("() => window.__DEMO_CTRL__.culledRoomsCount")
        page.screenshot(path=str(SHOT_DIR / fname))

    # Living room unobstructed Presentation Mode shot
    page.evaluate("() => { window.__DEMO_CTRL__.setFixedCamera('living_overview'); document.getElementById('btn-presentation').click(); }")
    page.wait_for_timeout(350)
    page.screenshot(path=str(SHOT_DIR / "living_presentation.png"))
    page.evaluate("() => document.getElementById('btn-exit-presentation').click()")

    night_shots = [
        ("bedroom_overview", "bedroom_night_balanced.png"),
        ("living_overview", "living_night_balanced.png"),
        ("kitchen_overview", "kitchen_night_balanced.png"),
        ("hallway_overview", "hallway_night_balanced.png"),
        ("bedroom2_overview", "bedroom2_night_balanced.png"),
    ]
    for cam_name, fname in night_shots:
        page.evaluate(
            f"""() => {{
                const c = window.__DEMO_CTRL__;
                c.setFixedCamera('{cam_name}');
                document.getElementById('btn-night').click();
                if (!c.tvOn) document.getElementById('btn-tv').click();
                if (!c.fanOn) document.getElementById('btn-fan').click();
                if (!c.acOn) document.getElementById('btn-ac').click();
            }}"""
        )
        page.wait_for_timeout(650)
        page.screenshot(path=str(SHOT_DIR / fname))

    return culled_by_room


def _benchmark_profile(
    p,
    *,
    preset_query: str,
    label: str,
    headless: bool,
    capture_shots: bool = False,
    run_ui_checks: bool = False,
) -> dict:
    launch_args = ["--window-size=1920,1080"] if not headless else []
    browser = p.chromium.launch(channel="msedge", headless=headless, args=launch_args)
    try:
        ctx = browser.new_context(viewport={"width": 1920, "height": 1080})
        page, cold_nav_ms, errors = _open_and_wait_ready(ctx, f"?camera=bedroom_overview&hour=10.0{preset_query}")
        banner_ok = BANNER_TEXT in page.locator("#simulation-banner").inner_text()

        page.evaluate("() => window.__DEMO_CTRL__.resetPerfSamples()")
        page.wait_for_timeout(1600)
        stat = page.evaluate("() => window.__DEMO_CTRL__.getPerfMetrics()")

        shot_culling = _capture_all_room_screenshots(page) if capture_shots else {}
        ui_checks = _test_ui_and_collision(page) if run_ui_checks else {}
        walk = _run_multiroom_walk(page, duration_s=10.8)

        return {
            "label": label,
            "headless": headless,
            "texCapPx": stat["texCapPx"],
            "bannerVerified": banner_ok,
            "consoleErrors": errors,
            "coldLoad": {
                "navToReadyMs": round(cold_nav_ms, 1),
                "threeInitMs": stat["loadMs"],
                "compileAsyncMs": stat["compileMs"],
            },
            "gpuMemory": {
                "vramMb": stat["vramMb"],
                "uniqueTextures": stat["uniqueTextures"],
                "rendererTextures": stat["rendererTextures"],
            },
            "stationary": {
                "fps": round(stat["fps"], 2),
                "avgMs": round(stat["avgMs"], 2),
                "p95Ms": round(stat["p95Ms"], 2),
                "p99Ms": round(stat["p99Ms"], 2),
                "maxMs": round(stat["maxMs"], 2),
                "triangles": stat["triangles"],
                "calls": stat["calls"],
                "culledRooms": stat["culledRooms"],
                "totalRooms": stat["totalRooms"],
                "instancedGroups": stat["instancedGroups"],
                "samples": stat["samples"],
            },
            "sustainedWalk10s": {
                "durationS": walk["walkDurationS"],
                "fps": round(walk["fps"], 2),
                "avgMs": round(walk["avgMs"], 2),
                "p95Ms": round(walk["p95Ms"], 2),
                "p99Ms": round(walk["p99Ms"], 2),
                "maxMs": round(walk["maxMs"], 2),
                "triangles": walk["triangles"],
                "calls": walk["calls"],
                "roomsVisited": walk["roomsVisited"],
                "maxCulledPerVisitedRoom": walk["maxCulledPerVisitedRoom"],
                "samples": walk["samples"],
            },
            "shotCullingByRoom": shot_culling,
            "uiAndCollision": ui_checks,
        }
    finally:
        browser.close()


def main() -> None:
    power_scheme = _read_power_scheme()
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "demo.backend.app:app", "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_for_server(f"{BASE_URL}/api/health")
        with sync_playwright() as p:
            tier_512_headless = _benchmark_profile(
                p,
                preset_query="&texcap=512",
                label="Balanced 512px Tier Baseline (Headless)",
                headless=True,
                capture_shots=False,
                run_ui_checks=False,
            )
            tier_1k_headless = _benchmark_profile(
                p,
                preset_query="",
                label="Balanced 1K Main + 1024 Lightmaps + 512 Props (Headless)",
                headless=True,
                capture_shots=True,
                run_ui_checks=True,
            )
            high_headless = _benchmark_profile(
                p,
                preset_query="&preset=High",
                label="High (needs stronger GPU) 1K/1024 (Headless)",
                headless=True,
                capture_shots=False,
                run_ui_checks=False,
            )
            bal_visible = _benchmark_profile(
                p,
                preset_query="",
                label="Balanced 1K Main + 1024 Lightmaps - Visible Window",
                headless=False,
                capture_shots=False,
                run_ui_checks=False,
            )

        bake_info = json.loads(BAKE_REPORT.read_text(encoding="utf-8")) if BAKE_REPORT.exists() else {}
        report = {
            "step": "3b_full_house_perf",
            "hardware_baseline": "Intel Core i5-1335U / Iris Xe iGPU (Windows, Edge, 1920x1080)",
            "windows_power_scheme": power_scheme,
            "default_preset": "Balanced",
            "stop_rule_visible_walk_p95_ms": 25.0,
            "assets_and_bake": bake_info,
            "runs": {
                "balanced_512_baseline_headless": tier_512_headless,
                "balanced_1k_1024_headless": tier_1k_headless,
                "high_1k_1024_headless": high_headless,
                "balanced_1k_1024_visible": bal_visible,
            },
        }
        PERF_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
