"""Capture Step 3a day/night 1080p Playwright screenshots and honest frame-time metrics."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

DEMO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DEMO_ROOT.parent
SCREENSHOT_DIR = DEMO_ROOT / "screenshots"
PERF_DIR = DEMO_ROOT / "perf"
URL_BASE = "http://127.0.0.1:8000"


def _wait_for_server(timeout_s: float = 15.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            r = httpx.get(f"{URL_BASE}/api/health", timeout=1.5)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError("Local FastAPI server did not become ready in time.")


def _collect_preset_metrics(page, preset: str) -> dict:
    errors: list[str] = []
    failed_reqs: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on("requestfailed", lambda req: failed_reqs.append(f"{req.url}: {req.failure}"))

    # Day capture & measurement
    page.goto(f"{URL_BASE}/?preset={preset}&camera=overview&hour=10", wait_until="networkidle")
    page.wait_for_function("() => Boolean(window.__DEMO_CTRL__) && window.__DEMO_CTRL__.getPerfMetrics().samples >= 120", timeout=25000)

    # Toggle fan on and test WASD avatar walking step before capturing overview
    page.click("#btn-fan")
    page.wait_for_timeout(1200)
    day_metrics = page.evaluate("() => window.__DEMO_CTRL__.getPerfMetrics()")
    webgl_info = page.evaluate(
        "() => { const gl = document.getElementById('scene-canvas').getContext('webgl2'); "
        "const ext = gl && gl.getExtension('WEBGL_debug_renderer_info'); "
        "return { renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'unknown', "
        "vendor: ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : 'unknown' }; }"
    )
    page.screenshot(path=str(SCREENSHOT_DIR / f"bedroom_day_{preset.lower()}.png"))

    # Night capture (switch via Night button so lamp + lightmap transition trigger cleanly)
    page.click("#btn-night")
    page.wait_for_timeout(1200)
    night_metrics = page.evaluate("() => window.__DEMO_CTRL__.getPerfMetrics()")
    page.screenshot(path=str(SCREENSHOT_DIR / f"bedroom_night_{preset.lower()}.png"))

    # Also test interactive avatar walking on floor + slider API sync on Balanced
    walk_before = page.evaluate("() => ({x: window.__DEMO_CTRL__.avatarPos.x, z: window.__DEMO_CTRL__.avatarPos.z})")
    page.keyboard.down("KeyD")
    page.wait_for_timeout(600)
    page.keyboard.up("KeyD")
    page.wait_for_timeout(200)
    walk_after = page.evaluate("() => ({x: window.__DEMO_CTRL__.avatarPos.x, z: window.__DEMO_CTRL__.avatarPos.z})")

    return {
        "preset": preset,
        "viewport": "1920x1080",
        "webgl": webgl_info,
        "day": day_metrics,
        "night": night_metrics,
        "walk_test_delta_m": round(
            ((walk_after["x"] - walk_before["x"]) ** 2 + (walk_after["z"] - walk_before["z"]) ** 2) ** 0.5,
            3,
        ),
        "console_errors": errors,
        "failed_requests": failed_reqs,
    }


def main() -> int:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    PERF_DIR.mkdir(parents=True, exist_ok=True)

    proc = subprocess.Popen(
        [sys.executable, "-m", "demo.backend.app"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_server()
        results: dict[str, dict] = {}
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                channel="msedge",
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=d3d11",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                ],
            )
            try:
                for preset in ("Balanced", "High"):
                    ctx = browser.new_context(viewport={"width": 1920, "height": 1080})
                    page = ctx.new_page()
                    results[preset] = _collect_preset_metrics(page, preset)
                    ctx.close()
            finally:
                browser.close()

        bake_report_path = PERF_DIR / "bake_report.json"
        bake_report = json.loads(bake_report_path.read_text(encoding="utf-8")) if bake_report_path.exists() else {}
        summary = {
            "step": "3a_bedroom_vertical_slice",
            "host_cpu": "13th Gen Intel Core i5-1335U",
            "presets": results,
            "bake_and_assets": bake_report,
        }
        out_path = PERF_DIR / "step3a_bedroom_perf.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
