"""Measure Step 6 visible/headless 4-room route walks comparing Balanced vs Quality (1.0x SMAA, no bloom)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

DEMO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DEMO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.perf.measure_step4 import (
    BANNER_TEXT,
    BAKE_REPORT,
    SHOT_DIR,
    _open_ready,
    _read_power_telemetry,
    _wait_for_server,
)

PERF_OUT = DEMO_ROOT / "perf" / "step6_presets_perf.json"
PORT = 8018
BASE_URL = f"http://127.0.0.1:{PORT}"


def _run_step4_route_walk(page, duration_s: float = 10.8) -> dict:
    """Exact Step 4 walk route (bedroom_1 -> living_room -> hallway -> kitchen) with panel & presses."""
    page.evaluate(
        """() => {
            const c = window.__DEMO_CTRL__;
            c.setFixedCamera(null);
            c.placeAvatar(-0.98, -1.65, Math.PI * 0.72);
            c.selectNearbyDevice();
            for (const rk of ['bedroom_1', 'living_room', 'kitchen', 'hallway', 'bedroom_2']) {
                c.setRoomLampOn(rk, true);
                if (c.deviceState[rk]) {
                    c.deviceState[rk].fanOn = true;
                    c.deviceState[rk].acOn = true;
                }
            }
            c.setTvOn(true);
            c.resetPerfSamples();
            window.__WALK_LOG__ = { rooms: ['bedroom_1'], pressesSent: 0, panelOpenTicks: 0 };
        }"""
    )

    waypoints = [
        (0.0, (-4.10, -1.20)),   # bedroom_1 -> living_room
        (2.4, (-4.15, -4.35)),   # living_room -> hallway
        (4.6, (-5.80, -9.20)),   # hallway -> kitchen
        (7.8, (2.20, -4.40)),    # kitchen -> hallway east
    ]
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

    import time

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
    samples = max(1, int(m["samples"]))
    cnt = int(m["framesOver25MsCount"])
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
        "roomTransitionCount": m["roomTransitionCount"],
        "pressesSentInFlight": out["log"]["pressesSent"],
        "panelOpenTicks": out["log"]["panelOpenTicks"],
        "framesOver25MsCount": cnt,
        "framesOver25MsPct": round((100.0 * cnt) / samples, 2),
        "framesOver25MsTransitionCount": m["framesOver25MsTransitionCount"],
        "framesOver25MsRandomCount": m["framesOver25MsRandomCount"],
        "framesOver25MsEvents": m["framesOver25MsEvents"][:25],
    }


def _capture_step6_screenshots(page) -> None:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Step 6 Telemetry + Cue Bars + MI Panel screenshot in Bedroom 1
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
    page.wait_for_timeout(250)
    page.click("#mi-btn-down")
    page.wait_for_timeout(300)
    page.evaluate("() => { const p = document.getElementById('control-panel'); p.scrollTop = p.scrollHeight; }")
    page.wait_for_timeout(250)
    page.screenshot(path=str(SHOT_DIR / "step6_telemetry_cues.png"))
    page.evaluate("() => { document.getElementById('control-panel').scrollTop = 0; }")

    # 2. Living Room Day HUD Open (verify TV still clean with Step 6 UI)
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
    page.wait_for_timeout(450)
    page.screenshot(path=str(SHOT_DIR / "living_day_balanced.png"))

    # 3. Step 7 Comparison Modal Screenshot
    page.click("#btn-open-comparison")
    page.wait_for_timeout(150)
    page.click("#btn-run-comparison")
    page.wait_for_selector("#cmp-table-body tr:nth-child(5)", timeout=15000)
    page.wait_for_timeout(200)
    page.screenshot(path=str(SHOT_DIR / "step7_comparison_modal.png"))
    page.click("#btn-close-comparison")
    page.wait_for_timeout(150)


def _run_profile(p, *, preset: str, label: str, headless: bool, capture: bool = False) -> dict:
    launch_args = ["--window-size=1920,1080"] if not headless else []
    browser = p.chromium.launch(channel="msedge", headless=headless, args=launch_args)
    try:
        ctx = browser.new_context(viewport={"width": 1920, "height": 1080})
        query = f"?camera=bedroom_overview&hour=10.0&preset={preset.lower()}"
        page, nav_ms, errors = _open_ready(ctx, query)
        banner_ok = BANNER_TEXT in page.locator("#simulation-banner").inner_text()

        page.evaluate("() => window.__DEMO_CTRL__.resetPerfSamples()")
        page.wait_for_timeout(1500)
        stat = page.evaluate("() => window.__DEMO_CTRL__.getPerfMetrics()")

        if capture:
            _capture_step6_screenshots(page)

        walk = _run_step4_route_walk(page, duration_s=10.8)
        return {
            "label": label,
            "preset": preset,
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
            "step4RouteWalk": walk,
        }
    finally:
        browser.close()


def main() -> None:
    pwr = _read_power_telemetry()
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "demo.backend.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--log-level",
            "warning",
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_for_server(f"{BASE_URL}/api/health")
        with sync_playwright() as p:
            bal_headless = _run_profile(
                p,
                preset="Balanced",
                label="Balanced (0.75x, BasicShadowMap, 2-adj cap) - Headless",
                headless=True,
                capture=True,
            )
            bal_visible = _run_profile(
                p,
                preset="Balanced",
                label="Balanced (0.75x, BasicShadowMap, 2-adj cap) - Visible",
                headless=False,
                capture=False,
            )
            qual_headless = _run_profile(
                p,
                preset="Quality",
                label="Quality (1.0x SMAA only, no bloom, BasicShadowMap, 2-adj cap) - Headless",
                headless=True,
                capture=False,
            )
            qual_visible = _run_profile(
                p,
                preset="Quality",
                label="Quality (1.0x SMAA only, no bloom, BasicShadowMap, 2-adj cap) - Visible",
                headless=False,
                capture=False,
            )

        bake_info = json.loads(BAKE_REPORT.read_text(encoding="utf-8")) if BAKE_REPORT.exists() else {}
        report = {
            "step": "6_route_parity_and_preset_comparison",
            "hardware_baseline": "Intel Core i5-1335U / Iris Xe iGPU (Windows, Edge, 1920x1080)",
            "power_telemetry": pwr,
            "route": "bedroom_1 -> living_room -> hallway -> kitchen (with MI panel open + async presses)",
            "target_p95_ms": 20.0,
            "stop_rule_p95_ms": 25.0,
            "target_over25ms_pct": 1.0,
            "assets_and_bake": bake_info,
            "runs": {
                "balanced_headless": bal_headless,
                "balanced_visible": bal_visible,
                "quality_headless": qual_headless,
                "quality_visible": qual_visible,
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
