"""Measure Bedroom 1 + Living Room WebGL performance (cold load, 10+ s walk/anim, visible Edge) and capture screenshots."""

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
PERF_OUT = DEMO_ROOT / "perf" / "step3b_two_rooms_perf.json"
BAKE_REPORT = DEMO_ROOT / "perf" / "bake_2rooms_report.json"

BANNER_TEXT = "Simulated decoder and households. Not a real BCI. No patient data."
PORT = 8012
BASE_URL = f"http://127.0.0.1:{PORT}"


def _wait_for_server(url: str, timeout_s: float = 20.0) -> None:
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
    page.wait_for_selector("#loading-overlay.hidden", state="attached", timeout=30000)
    nav_to_ready_ms = (time.perf_counter() - t0) * 1000.0
    page.wait_for_timeout(1200)
    return page, nav_to_ready_ms, errors


def _run_sustained_walk_and_anim(page, duration_s: float = 10.6) -> dict:
    """Exercise 10+ seconds of follow camera, doorway traversal, walking clip crossfades, fan, AC, lamp & TV."""
    page.evaluate(
        """() => {
            const ctrl = window.__DEMO_CTRL__;
            ctrl.setFixedCamera(null);
            ctrl.placeAvatar(-0.90, 0.30, Math.PI * 0.7);
            ctrl.setRoomLampOn('bedroom', true);
            ctrl.setRoomLampOn('living_room', true);
            ctrl.setFanOn(true);
            ctrl.setAcOn(true);
            ctrl.setTvOn(true);
            ctrl.resetPerfSamples();
        }"""
    )

    rooms_seen: list[str] = []
    waypoints = [
        (0.0, (-2.60, -0.85)),   # Approach partition doorway from Bedroom
        (2.4, (-5.40, -0.45)),   # Cross doorway into Living Room
        (5.0, (-8.15, -0.10)),   # Walk by floor lamp & sofa
        (7.5, (-3.65, -0.45)),   # Return toward doorway & dining edge
        (9.2, (-1.15, 0.25)),    # Back into Bedroom 1
    ]
    next_idx = 0
    t_start = time.perf_counter()
    while (elapsed := time.perf_counter() - t_start) < duration_s:
        if next_idx < len(waypoints) and elapsed >= waypoints[next_idx][0]:
            wx, wz = waypoints[next_idx][1]
            page.evaluate(f"() => window.__DEMO_CTRL__.walkToPoint({wx}, {wz})")
            if next_idx == 2:
                # Flip Living Room fan & AC on as active room becomes living_room
                page.evaluate("() => { window.__DEMO_CTRL__.setFanOn(true); window.__DEMO_CTRL__.setAcOn(true); }")
            next_idx += 1
        cur_room = page.evaluate("() => window.__DEMO_CTRL__.currentRoom")
        if cur_room not in rooms_seen:
            rooms_seen.append(cur_room)
        page.wait_for_timeout(180)

    metrics = page.evaluate("() => window.__DEMO_CTRL__.getPerfMetrics()")
    pos = page.evaluate("() => ({ x: window.__DEMO_CTRL__.avatarPos.x, z: window.__DEMO_CTRL__.avatarPos.z })")
    metrics["walkDurationS"] = round(time.perf_counter() - t_start, 2)
    metrics["roomsVisited"] = rooms_seen
    metrics["finalPos"] = {"x": round(pos["x"], 3), "z": round(pos["z"], 3)}
    return metrics


def _test_wall_collision(page) -> dict:
    """Confirm avatar cannot walk through solid Bedroom/Living Room partition wall away from doorway."""
    before = page.evaluate(
        """() => {
            const c = window.__DEMO_CTRL__;
            c.placeAvatar(-2.45, 1.40, 0.0);
            c.walkQueue = [];
            return { x: c.avatarPos.x, z: c.avatarPos.z };
        }"""
    )
    # Try moving West across solid partition wall at Z = 1.40 (doorway is Z in [-1.35, -0.35])
    page.evaluate(
        """() => {
            const c = window.__DEMO_CTRL__;
            c.walkToPoint(-4.20, 1.40);
        }"""
    )
    page.wait_for_timeout(900)
    # Also directly push via resolveCollision test at partition seam (X = -2.90, Z = +1.40)
    blocked = page.evaluate(
        """() => {
            const c = window.__DEMO_CTRL__;
            const prevRoom = c.currentRoom;
            c.placeAvatar(-2.90, 1.40);
            return { clampedX: c.avatarPos.x, clampedZ: c.avatarPos.z, room: c.currentRoom, prevRoom };
        }"""
    )
    return {"start": before, "solidWallClamp": blocked, "passed": blocked["clampedX"] > -2.90}


def _benchmark_profile(p, *, preset_query: str, label: str, headless: bool, capture_shots: bool = False) -> dict:
    launch_args = ["--window-size=1920,1080"] if not headless else []
    browser = p.chromium.launch(channel="msedge", headless=headless, args=launch_args)
    try:
        ctx = browser.new_context(viewport={"width": 1920, "height": 1080})

        # 1. Cold load timing + banner check
        cold_query = f"?camera=bedroom_overview&hour=10.0{preset_query}"
        page, cold_nav_ms, errors = _open_and_wait_ready(ctx, cold_query)
        banner_ok = BANNER_TEXT in page.locator("#simulation-banner").inner_text()

        # Stationary idle framing metrics (1.8s sample)
        page.evaluate("() => window.__DEMO_CTRL__.resetPerfSamples()")
        page.wait_for_timeout(1800)
        static_metrics = page.evaluate("() => window.__DEMO_CTRL__.getPerfMetrics()")
        static_metrics["coldNavToReadyMs"] = round(cold_nav_ms, 1)

        if capture_shots:
            SHOT_DIR.mkdir(parents=True, exist_ok=True)
            tag = "high" if "High" in preset_query else "balanced"
            page.evaluate(
                """() => {
                    document.getElementById('btn-day').click();
                }"""
            )
            page.wait_for_timeout(450)
            page.screenshot(path=str(SHOT_DIR / f"bedroom_day_{tag}.png"))

            # Night bedroom overview with lamp glowing, fan spinning, AC swinging
            page.evaluate(
                """() => {
                    const c = window.__DEMO_CTRL__;
                    document.getElementById('btn-night').click();
                    if (!c.fanOn) document.getElementById('btn-fan').click();
                    if (!c.acOn) document.getElementById('btn-ac').click();
                }"""
            )
            page.wait_for_timeout(850)
            page.screenshot(path=str(SHOT_DIR / f"bedroom_night_{tag}.png"))

            # Living room Day + Night shots (avatar visible inside Living Room)
            page.evaluate(
                """() => {
                    const c = window.__DEMO_CTRL__;
                    c.setFixedCamera('living_overview');
                    document.getElementById('btn-day').click();
                    if (!c.tvOn) document.getElementById('btn-tv').click();
                    if (!c.fanOn) document.getElementById('btn-fan').click();
                    if (!c.acOn) document.getElementById('btn-ac').click();
                }"""
            )
            page.wait_for_timeout(850)
            page.screenshot(path=str(SHOT_DIR / f"living_day_{tag}.png"))

            page.evaluate(
                """() => {
                    const c = window.__DEMO_CTRL__;
                    document.getElementById('btn-night').click();
                    if (!c.tvOn) document.getElementById('btn-tv').click();
                }"""
            )
            page.wait_for_timeout(850)
            page.screenshot(path=str(SHOT_DIR / f"living_night_{tag}.png"))

        # 2. Sustained 10.6s walking + device animation + doorway room switch benchmark
        walk_metrics = _run_sustained_walk_and_anim(page, duration_s=10.6)
        collision_check = _test_wall_collision(page)

        return {
            "label": label,
            "headless": headless,
            "viewport": "1920x1080",
            "bannerVerified": banner_ok,
            "consoleErrors": errors,
            "coldLoad": {
                "navToReadyMs": static_metrics["coldNavToReadyMs"],
                "threeInitMs": static_metrics["loadMs"],
            },
            "stationary": {
                "fps": round(static_metrics["fps"], 2),
                "avgMs": round(static_metrics["avgMs"], 2),
                "p95Ms": round(static_metrics["p95Ms"], 2),
                "p99Ms": round(static_metrics["p99Ms"], 2),
                "maxMs": round(static_metrics["maxMs"], 2),
                "triangles": static_metrics["triangles"],
                "calls": static_metrics["calls"],
                "culledRooms": static_metrics["culledRooms"],
                "visibleRooms": static_metrics["visibleRooms"],
                "instancedGroups": static_metrics["instancedGroups"],
                "samples": static_metrics["samples"],
            },
            "sustainedWalk10s": {
                "durationS": walk_metrics["walkDurationS"],
                "fps": round(walk_metrics["fps"], 2),
                "avgMs": round(walk_metrics["avgMs"], 2),
                "p95Ms": round(walk_metrics["p95Ms"], 2),
                "p99Ms": round(walk_metrics["p99Ms"], 2),
                "maxMs": round(walk_metrics["maxMs"], 2),
                "triangles": walk_metrics["triangles"],
                "calls": walk_metrics["calls"],
                "instancedGroups": walk_metrics["instancedGroups"],
                "roomsVisited": walk_metrics["roomsVisited"],
                "samples": walk_metrics["samples"],
            },
            "collisionCheck": collision_check,
        }
    finally:
        browser.close()


def main() -> None:
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "demo.backend.app:app", "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_for_server(f"{BASE_URL}/api/health")
        with sync_playwright() as p:
            bal_headless = _benchmark_profile(
                p,
                preset_query="",
                label="Balanced (Default) - Headless",
                headless=True,
                capture_shots=True,
            )
            high_headless = _benchmark_profile(
                p,
                preset_query="&preset=High",
                label="High (needs stronger GPU) - Headless",
                headless=True,
                capture_shots=True,
            )
            bal_visible = _benchmark_profile(
                p,
                preset_query="",
                label="Balanced (Default) - Visible Window",
                headless=False,
                capture_shots=False,
            )

        bake_info = json.loads(BAKE_REPORT.read_text(encoding="utf-8")) if BAKE_REPORT.exists() else {}
        report = {
            "step": "3b_two_rooms_perf",
            "hardware_baseline": "Intel Core i5-1335U / Iris Xe iGPU (Windows, Edge)",
            "default_preset": "Balanced",
            "assets_and_bake": bake_info,
            "runs": {
                "balanced_headless": bal_headless,
                "high_headless": high_headless,
                "balanced_visible": bal_visible,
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
