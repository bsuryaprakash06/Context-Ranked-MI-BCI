"""Measure Step 4 full 6-room walking performance with MI panel open & async presses in flight, plus >25ms spike logging."""

from __future__ import annotations

import ctypes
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
PERF_OUT = DEMO_ROOT / "perf" / "step4_house_perf.json"
BAKE_REPORT = DEMO_ROOT / "perf" / "bake_house_report.json"

BANNER_TEXT = "Simulated decoder and households. Not a real BCI. No patient data."
PORT = 8018
BASE_URL = f"http://127.0.0.1:{PORT}"


def _read_power_telemetry() -> dict:
    scheme = "unknown"
    try:
        scheme = subprocess.check_output(["powercfg", "/getactivescheme"], text=True, timeout=3).strip()
    except Exception as exc:
        scheme = f"error: {exc}"

    overlay_guid = "unknown"
    overlay_label = "unknown"
    try:
        guid_buf = ctypes.create_string_buffer(16)
        res = ctypes.windll.powrprof.PowerGetEffectiveOverlayScheme(guid_buf)
        if res == 0:
            import uuid

            g = str(uuid.UUID(bytes_le=guid_buf.raw))
            overlay_guid = g
            overlay_map = {
                "ded574b5-45a0-4f42-8737-46345c09c238": "Best performance",
                "00000000-0000-0000-0000-000000000000": "Balanced",
                "961cc777-2547-4f9d-8174-7d86181b8a7a": "Best power efficiency",
                "3af9b8d9-7c97-431d-ad78-34a8bfed4355": "Balanced (Modern Standby)",
            }
            overlay_label = overlay_map.get(g.lower(), f"Custom ({g})")
    except Exception as exc:
        overlay_guid = f"error: {exc}"

    power_line = "unknown"
    battery_pct = None
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Add-Type -AssemblyName System.Windows.Forms; $p=[System.Windows.Forms.SystemInformation]::PowerStatus; \"$($p.PowerLineStatus)|$([math]::Round($p.BatteryLifePercent*100))\"",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = out.split("|")
        power_line = parts[0]
        battery_pct = int(parts[1])
    except Exception:
        pass

    return {
        "powercfg_active_scheme": scheme,
        "windows_overlay_guid": overlay_guid,
        "windows_overlay_mode": overlay_label,
        "power_line_status": power_line,
        "battery_pct": battery_pct,
    }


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


def _open_ready(context, query: str) -> tuple:
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
    page.on("console", lambda msg: errors.append(f"console.{msg.type}: {msg.text}") if msg.type == "error" else None)

    t0 = time.perf_counter()
    page.goto(f"{BASE_URL}/{query}", wait_until="domcontentloaded")
    page.wait_for_selector("#loading-overlay.hidden", state="attached", timeout=45000)
    nav_ms = (time.perf_counter() - t0) * 1000.0
    page.wait_for_timeout(1200)
    return page, nav_ms, errors


def _run_walk_with_mi_panel_and_presses(page, duration_s: float = 10.8) -> dict:
    """Walk 10.8s across rooms while auto-opening MI panel near devices & firing async /api/press calls."""
    page.evaluate(
        """() => {
            const c = window.__DEMO_CTRL__;
            c.setFixedCamera(null);
            c.placeAvatar(-0.98, -1.65, Math.PI * 0.72);
            c.selectNearbyDevice(); // Open Bedside Lamp MI panel immediately
            for (const rk of ['bedroom_1', 'living_room', 'kitchen', 'hallway', 'bedroom_2']) {
                c.setRoomLampOn(rk, true);
                if (c.deviceState[rk]) {
                    c.deviceState[rk].fanOn = true;
                    c.deviceState[rk].acOn = true;
                }
            }
            c.setTvOn(true);
            c.resetPerfSamples();
            window.__WALK_LOG__ = { rooms: [], pressesSent: 0, panelOpenTicks: 0 };
        }"""
    )

    waypoints = [
        (0.0, (-4.10, -1.20)),   # Bedroom 1 -> Living Room
        (2.4, (-4.15, -4.35)),   # Living Room -> Hallway
        (4.6, (-5.80, -9.20)),   # Hallway -> Kitchen Island
        (7.8, (2.20, -4.40)),    # Kitchen -> Hallway East
    ]
    # Periodic non-blocking async MI button presses & panel proximity keep-open in JS loop
    page.evaluate(
        """() => {
            const actions = ['mi-btn-up', 'mi-btn-down', 'mi-btn-select', 'mi-btn-undo'];
            let step = 0;
            if (window.__MI_TIMER__) clearInterval(window.__MI_TIMER__);
            window.__MI_TIMER__ = setInterval(() => {
                const c = window.__DEMO_CTRL__;
                const log = window.__WALK_LOG__;
                if (!log.rooms.includes(c.currentRoom)) log.rooms.push(c.currentRoom);
                if (!c.selectedDevice && c.nearbyDevice) {
                    c.selectNearbyDevice();
                }
                const panel = document.getElementById('mi-panel');
                if (panel && !panel.classList.contains('hidden')) {
                    log.panelOpenTicks += 1;
                    const nxtBtn = document.getElementById('btn-next-episode');
                    if (nxtBtn && !nxtBtn.classList.contains('hidden')) {
                        nxtBtn.click();
                    } else {
                        document.getElementById(actions[step % actions.length]).click();
                        log.pressesSent += 1;
                        step += 1;
                    }
                }
            }, 680);
        }"""
    )

    t_start = time.perf_counter()
    for t_off, (wx, wz) in waypoints:
        rem = t_off - (time.perf_counter() - t_start)
        if rem > 0:
            page.wait_for_timeout(int(rem * 1000))
        page.evaluate(f"() => window.__DEMO_CTRL__.walkToPoint({wx}, {wz})")

    rem_end = duration_s - (time.perf_counter() - t_start)
    if rem_end > 0:
        page.wait_for_timeout(int(rem_end * 1000))

    elapsed = round(time.perf_counter() - t_start, 2)
    out = page.evaluate(
        """() => {
            clearInterval(window.__MI_TIMER__);
            return {
                metrics: window.__DEMO_CTRL__.getPerfMetrics(),
                log: window.__WALK_LOG__,
            };
        }"""
    )
    m = out["metrics"]
    return {
        "durationS": elapsed,
        "fps": round(m["fps"], 2),
        "avgMs": round(m["avgMs"], 2),
        "p95Ms": round(m["p95Ms"], 2),
        "p99Ms": round(m["p99Ms"], 2),
        "maxMs": round(m["maxMs"], 2),
        "samples": m["samples"],
        "triangles": m["triangles"],
        "calls": m["calls"],
        "roomsVisited": out["log"]["rooms"],
        "pressesSentInFlight": out["log"]["pressesSent"],
        "panelOpenTicks": out["log"]["panelOpenTicks"],
        "framesOver25MsCount": m["framesOver25MsCount"],
        "framesOver25MsTransitionCount": m["framesOver25MsTransitionCount"],
        "framesOver25MsRandomCount": m["framesOver25MsRandomCount"],
        "framesOver25MsEvents": m["framesOver25MsEvents"][:25],
    }


def _capture_updated_screenshots(page) -> None:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Fixed Living Room Day (HUD OPEN -> zero TV/HUD overlap!)
    page.evaluate(
        """() => {
            const c = window.__DEMO_CTRL__;
            c.clearSelectedDevice();
            c.setFixedCamera('living_overview');
            document.getElementById('btn-day').click();
            if (!c.tvOn) document.getElementById('btn-tv').click();
            if (!c.fanOn) document.getElementById('btn-fan').click();
        }"""
    )
    page.wait_for_timeout(500)
    page.screenshot(path=str(SHOT_DIR / "living_day_balanced.png"))

    # 2. Living Room Presentation Mode
    page.click("#btn-presentation")
    page.wait_for_timeout(300)
    page.screenshot(path=str(SHOT_DIR / "living_presentation.png"))
    page.click("#btn-exit-presentation")

    # 3. Fixed Kitchen Day (Fan unclipped + all 3 Barstools visible!)
    page.evaluate(
        """() => {
            const c = window.__DEMO_CTRL__;
            c.setFixedCamera('kitchen_overview');
            document.getElementById('btn-day').click();
            if (!c.fanOn) document.getElementById('btn-fan').click();
        }"""
    )
    page.wait_for_timeout(500)
    page.screenshot(path=str(SHOT_DIR / "kitchen_day_balanced.png"))

    # 4. Fixed Bathroom Day (Shower glass clearly framed + Chrome rails + "No devices here")
    page.evaluate(
        """() => {
            window.__DEMO_CTRL__.setFixedCamera('bathroom_overview');
            document.getElementById('btn-day').click();
        }"""
    )
    page.wait_for_timeout(500)
    page.screenshot(path=str(SHOT_DIR / "bathroom_day_balanced.png"))

    # 5. Bedroom 1 Step 4 Interactive MI Panel + Mini-Map + Simulated Press
    page.evaluate(
        """() => {
            const c = window.__DEMO_CTRL__;
            c.setFixedCamera('bedroom_overview');
            c.placeAvatar(-1.05, -1.55, Math.PI * 0.85);
            document.getElementById('btn-night').click();
            if (!c.fanOn) document.getElementById('btn-fan').click();
            c.selectNearbyDevice();
        }"""
    )
    page.wait_for_timeout(300)
    page.click("#mi-btn-down")
    page.wait_for_timeout(400)
    page.screenshot(path=str(SHOT_DIR / "bedroom_step4_mi_panel.png"))


def _run_profile(p, *, preset_query: str, label: str, headless: bool, capture: bool = False) -> dict:
    launch_args = ["--window-size=1920,1080"] if not headless else []
    browser = p.chromium.launch(channel="msedge", headless=headless, args=launch_args)
    try:
        ctx = browser.new_context(viewport={"width": 1920, "height": 1080})
        page, nav_ms, errors = _open_ready(ctx, f"?camera=bedroom_overview&hour=10.0{preset_query}")
        banner_ok = BANNER_TEXT in page.locator("#simulation-banner").inner_text()

        page.evaluate("() => window.__DEMO_CTRL__.resetPerfSamples()")
        page.wait_for_timeout(1600)
        stat = page.evaluate("() => window.__DEMO_CTRL__.getPerfMetrics()")

        if capture:
            _capture_updated_screenshots(page)

        walk = _run_walk_with_mi_panel_and_presses(page, duration_s=10.8)

        return {
            "label": label,
            "headless": headless,
            "bannerVerified": banner_ok,
            "consoleErrors": errors,
            "coldLoad": {
                "navToReadyMs": round(nav_ms, 1),
                "threeInitMs": stat["loadMs"],
                "compileAsyncMs": stat["compileMs"],
            },
            "stationary": {
                "fps": round(stat["fps"], 2),
                "avgMs": round(stat["avgMs"], 2),
                "p95Ms": round(stat["p95Ms"], 2),
                "p99Ms": round(stat["p99Ms"], 2),
                "maxMs": round(stat["maxMs"], 2),
                "framesOver25MsCount": stat["framesOver25MsCount"],
                "samples": stat["samples"],
            },
            "sustainedWalkWithMiPanel10s": walk,
        }
    finally:
        browser.close()


def main() -> None:
    pwr = _read_power_telemetry()
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "demo.backend.app:app", "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_for_server(f"{BASE_URL}/api/health")
        with sync_playwright() as p:
            bal_headless = _run_profile(
                p,
                preset_query="",
                label="Balanced (Default) Step 4 - Headless",
                headless=True,
                capture=True,
            )
            bal_visible = _run_profile(
                p,
                preset_query="",
                label="Balanced (Default) Step 4 - Visible Window (MI Panel + Async Presses)",
                headless=False,
                capture=False,
            )

        bake_info = json.loads(BAKE_REPORT.read_text(encoding="utf-8")) if BAKE_REPORT.exists() else {}
        report = {
            "step": "4_minimap_devices_and_mi_panel",
            "hardware_baseline": "Intel Core i5-1335U / Iris Xe iGPU (Windows, Edge, 1920x1080)",
            "power_telemetry": pwr,
            "stop_rule_visible_walk_p95_ms": 25.0,
            "assets_and_bake": bake_info,
            "runs": {
                "balanced_headless": bal_headless,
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
