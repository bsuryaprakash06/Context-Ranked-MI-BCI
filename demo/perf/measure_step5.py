"""Measure Step 5 walking smoothness (before vs after optimization) and room/day/night screenshots."""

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
    _run_walk_with_mi_panel_and_presses,
    _wait_for_server,
)

STEP4_PERF = DEMO_ROOT / "perf" / "step4_house_perf.json"
PERF_OUT = DEMO_ROOT / "perf" / "step5_house_perf.json"
PORT = 8018
BASE_URL = f"http://127.0.0.1:{PORT}"


def _with_pct(walk_metrics: dict) -> dict:
    samples = max(1, int(walk_metrics.get("samples", 0)))
    cnt = int(walk_metrics.get("framesOver25MsCount", 0))
    return {
        **walk_metrics,
        "framesOver25MsPct": round((100.0 * cnt) / samples, 2),
    }


def _capture_day_night_review_shots(page) -> None:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Bedroom 2 Day + Night check & Hallway entry lock check
    for cam, day_mode, fname in (
        ("bedroom2_overview", True, "bedroom2_day_balanced.png"),
        ("bedroom2_overview", False, "bedroom2_night_balanced.png"),
        ("hallway_overview", True, "hallway_day_balanced.png"),
        ("hallway_overview", False, "hallway_night_balanced.png"),
    ):
        page.evaluate(
            f"""() => {{
                const c = window.__DEMO_CTRL__;
                c.clearSelectedDevice();
                c.setFixedCamera('{cam}');
                document.getElementById('{'btn-day' if day_mode else 'btn-night'}').click();
                if (!c.fanOn) document.getElementById('btn-fan').click();
            }}"""
        )
        page.wait_for_timeout(550)
        page.screenshot(path=str(SHOT_DIR / fname))


def _run_step5_profile(p, *, label: str, headless: bool, capture_extra: bool = False) -> dict:
    launch_args = ["--window-size=1920,1080"] if not headless else []
    browser = p.chromium.launch(channel="msedge", headless=headless, args=launch_args)
    try:
        ctx = browser.new_context(viewport={"width": 1920, "height": 1080})
        page, nav_ms, errors = _open_ready(ctx, "?camera=bedroom_overview&hour=10.0")
        banner_ok = BANNER_TEXT in page.locator("#simulation-banner").inner_text()

        page.evaluate("() => window.__DEMO_CTRL__.resetPerfSamples()")
        page.wait_for_timeout(1600)
        stat = page.evaluate("() => window.__DEMO_CTRL__.getPerfMetrics()")

        if capture_extra:
            _capture_day_night_review_shots(page)

        walk = _with_pct(_run_walk_with_mi_panel_and_presses(page, duration_s=10.8))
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
            bal_headless = _run_step5_profile(
                p,
                label="Balanced (Default) Step 5 - Headless",
                headless=True,
                capture_extra=True,
            )
            bal_visible = _run_step5_profile(
                p,
                label="Balanced (Default) Step 5 - Visible Window (MI Panel + Async Presses)",
                headless=False,
                capture_extra=False,
            )

        before_summary = {}
        if STEP4_PERF.exists():
            s4 = json.loads(STEP4_PERF.read_text(encoding="utf-8"))
            s4_vis = s4.get("runs", {}).get("balanced_visible", {}).get("sustainedWalkWithMiPanel10s", {})
            if s4_vis:
                s4_n = max(1, int(s4_vis.get("samples", 1)))
                s4_c = int(s4_vis.get("framesOver25MsCount", 0))
                before_summary = {
                    "step4_visible_walk_fps": s4_vis.get("fps"),
                    "step4_visible_walk_p95_ms": s4_vis.get("p95Ms"),
                    "step4_visible_walk_over25ms_count": s4_c,
                    "step4_visible_walk_samples": s4_n,
                    "step4_visible_walk_over25ms_pct": round((100.0 * s4_c) / s4_n, 2),
                }

        after_vis = bal_visible["sustainedWalkWithMiPanel10s"]
        bake_info = json.loads(BAKE_REPORT.read_text(encoding="utf-8")) if BAKE_REPORT.exists() else {}
        report = {
            "step": "5_smoothness_and_device_polish",
            "hardware_baseline": "Intel Core i5-1335U / Iris Xe iGPU (Windows, Edge, 1920x1080)",
            "power_telemetry": pwr,
            "target_visible_walk_over25ms_pct": 1.0,
            "stop_rule_visible_walk_p95_ms": 25.0,
            "before_vs_after_visible_walk": {
                **before_summary,
                "step5_visible_walk_fps": after_vis["fps"],
                "step5_visible_walk_p95_ms": after_vis["p95Ms"],
                "step5_visible_walk_over25ms_count": after_vis["framesOver25MsCount"],
                "step5_visible_walk_samples": after_vis["samples"],
                "step5_visible_walk_over25ms_pct": after_vis["framesOver25MsPct"],
            },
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
