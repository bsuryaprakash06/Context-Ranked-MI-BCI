"""Automated Playwright UI test suite for Step 4 requirements (Edge)."""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[2]
BANNER_TEXT = "Simulated decoder and households. Not a real BCI. No patient data."
PORT = 8016
BASE_URL = f"http://127.0.0.1:{PORT}"


def _wait_ready(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"Server {url} not ready")


@pytest.fixture(scope="module")
def demo_page():
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "demo.backend.app:app", "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_ready(f"{BASE_URL}/api/health")
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            ctx = browser.new_context(viewport={"width": 1920, "height": 1080})
            page = ctx.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)

            page.goto(f"{BASE_URL}/?hour=22.5", wait_until="domcontentloaded")
            page.wait_for_selector("#loading-overlay.hidden", state="attached", timeout=45000)
            page.wait_for_timeout(450)
            yield page, errors
            assert errors == [], f"Unexpected browser errors: {errors}"
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_banner_in_all_modes_and_presentation(demo_page):
    page, _ = demo_page
    # 1. Free-play mode default
    assert BANNER_TEXT in page.locator("#simulation-banner").inner_text()
    assert page.locator("#simulation-banner").is_visible()
    assert "Free-play" in page.locator("#mode-badge").inner_text()

    # 2. Switch to Scenario mode -> banner visible, context sliders locked
    page.select_option("#mode-select", "scenario")
    page.wait_for_timeout(300)
    assert BANNER_TEXT in page.locator("#simulation-banner").inner_text()
    assert "Scenario" in page.locator("#mode-badge").inner_text()
    assert page.locator("#slider-hour").is_disabled()

    # 3. Presentation mode -> HUD & perf & MI panel hidden, permanent banner still visible
    page.click("#btn-presentation")
    page.wait_for_timeout(150)
    assert page.locator("#simulation-banner").is_visible()
    assert BANNER_TEXT in page.locator("#simulation-banner").inner_text()
    assert not page.locator("#control-panel").is_visible()
    assert not page.locator("#perf-overlay").is_visible()
    page.click("#btn-exit-presentation")

    # Restore Free-play
    page.select_option("#mode-select", "free_play")
    page.wait_for_timeout(250)


def test_high_preset_hidden_until_unlocked_and_auto_disables(demo_page):
    page, _ = demo_page
    assert page.locator("#opt-quality-preset").is_disabled()
    assert page.locator("#opt-high-preset").is_disabled()
    assert not page.locator("#chk-unlock-high").is_checked()
    page.check("#chk-unlock-high")
    assert not page.locator("#opt-quality-preset").is_disabled()
    assert not page.locator("#opt-high-preset").is_disabled()

    for preset_name in ("Quality", "High"):
        page.select_option("#preset-select", preset_name)
        page.wait_for_timeout(120)
        page.evaluate(
            "() => { window.__DEMO_CTRL__.frameTimesMs = Array.from({ length: 45 }, () => 40.0); }"
        )
        page.wait_for_timeout(200)
        assert page.locator("#preset-select").input_value() == "Balanced"
        assert page.locator("#preset-warning").is_visible()
        warn = page.locator("#preset-warning").inner_text().lower()
        assert preset_name.lower() in warn and "auto-disabled" in warn

    page.uncheck("#chk-unlock-high")
    assert page.locator("#opt-quality-preset").is_disabled()
    assert page.locator("#opt-high-preset").is_disabled()


def test_bathroom_has_no_devices_and_keeps_last_cue(demo_page):
    page, _ = demo_page
    # Put avatar in Hallway first so cue = entryway
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(1.0, -4.40)")
    page.wait_for_timeout(200)
    # Move into Bathroom
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(-2.45, -8.40)")
    page.wait_for_timeout(250)

    assert page.locator("#room-label").inner_text().strip().lower() == "bathroom"
    assert "no devices here" in page.locator("#no-devices-notice").inner_text().lower()
    assert page.locator("#no-devices-notice").is_visible()
    assert not page.locator("#device-controls").is_visible()
    assert not page.locator("#mi-panel").is_visible()
    assert not page.locator("#proximity-prompt").is_visible()
    assert "entryway" in page.locator("#cue-room").inner_text()


def test_ranked_panel_appears_only_near_devices_and_mi_buttons_work(demo_page):
    page, _ = demo_page
    # 1. Move to West Hallway far from all Hallway devices (> 3.2m from Fan at -1.10)
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(-4.50, -4.40)")
    page.wait_for_timeout(200)
    assert not page.locator("#mi-panel").is_visible()
    assert not page.locator("#proximity-prompt").is_visible()

    # 2. Try clicking a far device (Bedroom 1 Curtains check after entering Bedroom far corner)
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(-2.30, 1.90)")
    page.wait_for_timeout(200)
    # Distance from (-2.30, 1.90) to Wardrobe corner vs Fan (0.05, 0.10) = 2.96m > 2.75m, Lamp (-0.98, -2.18) = 4.29m
    assert not page.locator("#mi-panel").is_visible()
    far_ok = page.evaluate(
        "() => window.__DEMO_CTRL__.selectDevice({ roomKey: 'bedroom_1', id: 'lamp', label: 'Bedside Lamp', pos: [-0.98, -2.18] })"
    )
    assert far_ok is False
    assert not page.locator("#mi-panel").is_visible()

    # 3. Walk near Bedside Lamp in Bedroom 1 (-1.05, -1.50 -> dist ~0.68m)
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(-1.05, -1.50)")
    page.wait_for_timeout(200)
    assert page.locator("#proximity-prompt").is_visible()
    assert not page.locator("#mi-panel").is_visible()

    # Open via [E] / nearby button -> Ranked MI Panel appears with 12 commands & 4 MI buttons
    page.click("#btn-open-nearby")
    page.wait_for_timeout(200)
    assert page.locator("#mi-panel").is_visible()
    assert page.locator("#ranked-list li").count() == 12
    assert "Left fist = up" in page.locator("#mi-btn-up").inner_text()
    assert "Right fist = down" in page.locator("#mi-btn-down").inner_text()
    assert "Both feet = select" in page.locator("#mi-btn-select").inner_text()
    assert "Both fists = cancel/undo" in page.locator("#mi-btn-undo").inner_text()
    assert page.locator("#mi-target-cmd").is_visible()

    # 4. Accuracy slider 25% -> 95% & send a simulated MI press
    page.locator("#slider-accuracy").fill("85")
    page.locator("#slider-accuracy").dispatch_event("input")
    page.wait_for_timeout(150)
    assert page.locator("#val-accuracy").inner_text() == "85"

    page.click("#mi-btn-down")
    page.wait_for_timeout(200)
    assert page.locator("#mi-presses").inner_text() == "1"
    assert "Sent right_fist" in page.locator("#mi-feedback").inner_text()

    # 5. Walk far away from all room devices -> MI panel automatically hides
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(-2.30, 1.90)")
    page.wait_for_timeout(200)
    assert not page.locator("#mi-panel").is_visible()

    # 6. Direct 3D canvas mouse click on Bedside Lamp opens #mi-panel via raycasting
    page.evaluate("() => { window.__DEMO_CTRL__.setFixedCamera('bedroom_overview'); window.__DEMO_CTRL__.placeAvatar(-1.05, -1.50, Math.PI * 0.85); }")
    page.wait_for_timeout(250)
    lamp_xy = page.evaluate("() => window.__DEMO_CTRL__.getDeviceScreenPoint('bedroom_1', 'lamp')")
    assert lamp_xy is not None
    page.mouse.click(lamp_xy[0], lamp_xy[1])
    page.wait_for_timeout(250)
    assert page.locator("#mi-panel").is_visible()
    assert "Bedside Lamp" in page.locator("#mi-device-title").inner_text()

    # 7. Switch to Scenario mode -> target command displayed & MI press works
    page.select_option("#mode-select", "scenario")
    page.wait_for_timeout(250)
    assert "Scenario" in page.locator("#mode-badge").inner_text()
    assert page.locator("#mi-panel").is_visible()
    assert len(page.locator("#mi-target-cmd").inner_text().strip()) > 0
    page.click("#mi-btn-down")
    page.wait_for_timeout(200)
    assert page.locator("#mi-presses").inner_text() == "1"
    page.select_option("#mode-select", "free_play")
    page.wait_for_timeout(200)


def test_step5_wrong_command_undo_and_macro_visuals(demo_page):
    """Wrong decoded/executed command changes wrong 3D device; Undo reverses smoothly; Macro updates house."""
    page, _ = demo_page
    # Reset backend cleanly into fixed_menu at daytime with Lights On target & 95% accuracy
    init_state = page.evaluate(
        """async () => {
            const r = await fetch('/api/reset', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    mode: 'free_play',
                    strategy: 'fixed_menu',
                    seed: 42,
                    accuracy: 0.95,
                    room: 'bedroom',
                    hour_of_day: 10.0,
                    temp_c: 22.0,
                    light_pct: 85.0,
                    device_states: 'all_off',
                    target_command: 'Lights On',
                }),
            });
            return await r.json();
        }"""
    )
    page.goto(f"{BASE_URL}/?hour=10.0", wait_until="domcontentloaded")
    page.wait_for_selector("#loading-overlay.hidden", state="attached", timeout=45000)
    page.wait_for_timeout(300)

    # Stand near Bedside Lamp in Bedroom 1 and open MI panel
    page.evaluate("() => { window.__DEMO_CTRL__.placeAvatar(-1.05, -1.50); window.__DEMO_CTRL__.selectNearbyDevice(); }")
    page.wait_for_timeout(200)
    assert page.locator("#mi-panel").is_visible()

    # Step cursor cleanly to 'AC/Fan On' then select it -> wrong command turns on Fan & AC (not Lamp)
    names = [item["name"] for item in init_state["ranked_commands"]]
    ac_rank = names.index("AC/Fan On")
    for _ in range(18):
        st = page.evaluate("async () => (await fetch('/api/state')).json()")
        pos = st["navigation"]["pos"]
        if st["navigation"]["pending_undo"]:
            page.click("#mi-btn-undo")
        elif pos < ac_rank:
            page.click("#mi-btn-down")
        elif pos > ac_rank:
            page.click("#mi-btn-up")
        else:
            page.click("#mi-btn-select")
            page.wait_for_timeout(200)
            after_sel = page.evaluate("async () => (await fetch('/api/state')).json()")
            if after_sel["navigation"]["pending_undo"] and after_sel["navigation"]["pending_wrong_cmd"] == "AC/Fan On":
                break
        page.wait_for_timeout(120)

    page.wait_for_timeout(150)
    ds_wrong = page.evaluate("() => window.__DEMO_CTRL__.deviceState.bedroom_1")
    assert ds_wrong["fanOn"] is True
    assert ds_wrong["acOn"] is True
    assert ds_wrong["lampLevel"] == 0.0
    assert ds_wrong["fanVel"] > 0.2
    assert page.locator("#mi-mismatch-alert").is_visible()
    mismatch_txt = page.locator("#mi-mismatch-alert").inner_text()
    assert "Intended:" in mismatch_txt and "Executed:" in mismatch_txt

    # Undo reverses wrong device targets while fan coasts smoothly from in-flight speed
    for _ in range(5):
        page.click("#mi-btn-undo")
        page.wait_for_timeout(150)
        st_u = page.evaluate("async () => (await fetch('/api/state')).json()")
        if not st_u["navigation"]["pending_undo"]:
            break
    page.wait_for_timeout(100)
    ds_undone = page.evaluate("() => window.__DEMO_CTRL__.deviceState.bedroom_1")
    assert ds_undone["fanOn"] is False
    assert ds_undone["acOn"] is False

    # Execute macro 'Sleep' -> updates lamps, curtains, TV, and front door lock across rooms
    page.evaluate(
        """async () => {
            await fetch('/api/reset', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    mode: 'free_play',
                    strategy: 'fixed_menu',
                    seed: 42,
                    accuracy: 0.95,
                    room: 'bedroom',
                    hour_of_day: 10.0,
                    device_states: 'media_active',
                    target_command: 'Sleep',
                }),
            });
        }"""
    )
    page.goto(f"{BASE_URL}/?hour=10.0", wait_until="domcontentloaded")
    page.wait_for_selector("#loading-overlay.hidden", state="attached", timeout=45000)
    page.wait_for_timeout(300)
    page.evaluate("() => { window.__DEMO_CTRL__.placeAvatar(-1.05, -1.50); window.__DEMO_CTRL__.selectNearbyDevice(); }")
    page.wait_for_timeout(200)
    # selectNearbyDevice defaults target to device command; set target explicitly to 'Sleep' macro
    page.evaluate(
        """async () => {
            await fetch('/api/set_context', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ target_command: 'Sleep' }),
            });
        }"""
    )
    page.wait_for_timeout(120)

    sleep_rank = [item["name"] for item in page.evaluate("async () => (await fetch('/api/state')).json()")["ranked_commands"]].index("Sleep")
    for _ in range(18):
        st = page.evaluate("async () => (await fetch('/api/state')).json()")
        if st["navigation"]["completed"]:
            break
        if st["navigation"]["pending_undo"]:
            page.click("#mi-btn-undo")
        elif st["navigation"]["pos"] < sleep_rank:
            page.click("#mi-btn-down")
        elif st["navigation"]["pos"] > sleep_rank:
            page.click("#mi-btn-up")
        else:
            page.click("#mi-btn-select")
        page.wait_for_timeout(120)

    page.wait_for_timeout(200)
    final_st = page.evaluate("async () => (await fetch('/api/state')).json()")
    assert final_st["navigation"]["completed"] is True
    house_ds = page.evaluate("() => window.__DEMO_CTRL__.deviceState")
    assert house_ds["bedroom_1"]["lampLevel"] == 0.0
    assert house_ds["bedroom_1"]["curtainsOpen"] == 0.0
    assert house_ds["bedroom_2"]["curtainsOpen"] == 0.0
    assert house_ds["bedroom_1"]["acOn"] is True
    assert house_ds["living_room"]["tvOn"] is False
    assert house_ds["hallway"]["doorLocked"] is True


def test_step6_cue_bars_counters_logs_and_csv_header(demo_page):
    """Side panel shows 7 cue-reliability bars, counters, logs, and CSV export with non-paper header."""
    page, _ = demo_page
    assert page.locator("#cue-bars-wrap .cue-bar-row").count() == 7

    # Test decoded-press mismatch alert ("Intended: X, Executed: Y") on 25% accuracy
    page.evaluate(
        """async () => {
            await fetch('/api/reset', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    mode: 'scenario',
                    strategy: 'learned_multi_cue',
                    scenario: 'stationary_heterogeneous',
                    seed: 42,
                    accuracy: 0.25,
                }),
            });
        }"""
    )
    page.goto(f"{BASE_URL}/?hour=22.5", wait_until="domcontentloaded")
    page.wait_for_selector("#loading-overlay.hidden", state="attached", timeout=45000)
    page.wait_for_timeout(250)
    page.evaluate("() => { window.__DEMO_CTRL__.placeAvatar(-1.05, -1.50); window.__DEMO_CTRL__.selectNearbyDevice(); }")
    page.wait_for_timeout(180)

    saw_mismatch = False
    for _ in range(12):
        page.click("#mi-btn-down")
        page.wait_for_timeout(120)
        if page.locator("#mi-mismatch-alert").is_visible():
            txt = page.locator("#mi-mismatch-alert").inner_text()
            if "Intended:" in txt and "Executed:" in txt:
                saw_mismatch = True
                break
        st = page.evaluate("async () => (await fetch('/api/state')).json()")
        if st["navigation"]["episode_finished"]:
            break
    assert saw_mismatch

    # Verify session telemetry, cue bars, logs, and CSV export payload
    assert int(page.locator("#stat-presses").inner_text().split("/")[0]) >= 1
    assert page.locator("#session-log-list li").count() >= 1
    csv_text = page.evaluate("async () => await (await fetch('/api/export_csv')).text()")
    lines = csv_text.splitlines()
    assert lines[0].startswith("# demo session, not paper results")
    assert "seed" in lines[1] and "mode" in lines[1]
    assert ",scenario," in csv_text


def test_step7_comparison_modal_runs_5_strategies_with_label(demo_page):
    """Comparison modal runs batch 5-strategy evaluator and shows 'demo runs, not paper results'."""
    page, _ = demo_page
    page.click("#btn-open-comparison")
    page.wait_for_timeout(150)
    assert page.locator("#comparison-modal").is_visible()
    assert "demo runs, not paper results" in page.locator("#cmp-demo-label").inner_text()

    page.fill("#cmp-seed", "42")
    page.fill("#cmp-episodes", "20")
    page.click("#btn-run-comparison")
    page.wait_for_selector("#cmp-table-body tr:nth-child(5)", timeout=15000)
    table_text = page.locator("#cmp-table-body").inner_text()
    for expected in ("Fixed Menu", "Device State Only", "Fixed Equal Weights", "Learned Multi-Cue", "Oracle"):
        assert expected in table_text
    assert page.locator("#opt-quality-preset").is_disabled()
    assert page.locator("#opt-high-preset").is_disabled()
    assert "Quality" in page.locator("#preset-select").inner_text()

    page.click("#btn-close-comparison")
    page.wait_for_timeout(120)
    assert not page.locator("#comparison-modal").is_visible()


def test_missing_assets_shows_clear_recovery_message(demo_page):
    """When built GLB/lightmap/HDRI assets are absent, show instructions instead of a blank screen."""
    page, _ = demo_page
    err_page = page.context.new_page()
    err_list: list[str] = []
    err_page.on("pageerror", lambda e: err_list.append(str(e)))
    err_page.on("console", lambda m: err_list.append(m.text) if m.type == "error" else None)

    def _mock_missing(route):
        route.fulfill(
            status=200,
            content_type="application/json",
            body='{"ready":false,"active_root":"demo/frontend/dist/assets","total_required":21,"missing_count":21,"missing":["avatar.glb","bedroom_1.glb"],"instructions":["Extract bci-demo-assets-v1.zip into demo/frontend/public/ and rebuild.","Or rebuild locally in Blender 5.1+."]}',
        )

    err_page.route("**/api/assets_status", _mock_missing)
    err_page.goto(f"{BASE_URL}/", wait_until="domcontentloaded")
    err_page.wait_for_selector("#loading-help:not(.hidden)", timeout=15000)

    assert err_page.locator("#simulation-banner").is_visible()
    assert err_page.locator("#loading-overlay").is_visible()
    assert "3D Demo Assets Not Found" in err_page.locator("#loading-title").inner_text()
    help_txt = err_page.locator("#loading-help").inner_text()
    assert "bci-demo-assets-v1.zip" in help_txt
    assert "Blender" in help_txt
    assert err_list == []
    err_page.close()


