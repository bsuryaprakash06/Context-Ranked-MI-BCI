"""Automated Playwright UI test suite for Step 4 requirements (Edge)."""

from __future__ import annotations

import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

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


def _wait_two_frames(page) -> None:
    page.evaluate(
        "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
    )


def _get_api_state(page) -> dict:
    return page.evaluate("async () => (await fetch('/api/state')).json()")


def _wait_nav_change(page, prev_nav: dict, timeout_s: float = 10.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        st = _get_api_state(page)
        n = st["navigation"]
        if (
            n["presses"] != prev_nav["presses"]
            or n["pos"] != prev_nav["pos"]
            or n["pending_undo"] != prev_nav["pending_undo"]
            or n["completed"] != prev_nav["completed"]
            or n["episode_finished"] != prev_nav["episode_finished"]
        ):
            return st
        time.sleep(0.03)
    raise AssertionError(f"Navigation state did not change within {timeout_s}s from {prev_nav}")


def _wait_target_command(page, expected: str, timeout_s: float = 10.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        st = _get_api_state(page)
        if st.get("target_command") == expected:
            return st
        time.sleep(0.03)
    raise AssertionError(f"target_command did not become {expected!r} within {timeout_s}s")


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

            with page.expect_response(
                lambda r: "/api/set_context" in r.url and r.request.method == "POST",
                timeout=15000,
            ):
                page.goto(f"{BASE_URL}/?hour=22.5", wait_until="domcontentloaded")
                page.wait_for_selector("#loading-overlay.hidden", state="attached", timeout=45000)
                page.wait_for_function(
                    "() => Boolean(window.__DEMO_CTRL__) && (document.querySelector('#mode-badge')?.innerText || '').includes('Free-play')",
                    timeout=15000,
                )
            _wait_two_frames(page)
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
    expect(page.locator("#simulation-banner")).to_be_visible(timeout=5000)
    expect(page.locator("#simulation-banner")).to_contain_text(BANNER_TEXT, timeout=5000)
    expect(page.locator("#mode-badge")).to_contain_text("Free-play", timeout=10000)

    # 2. Switch to Scenario mode -> banner visible, context sliders locked
    page.select_option("#mode-select", "scenario")
    expect(page.locator("#mode-badge")).to_contain_text("Scenario", timeout=10000)
    expect(page.locator("#simulation-banner")).to_contain_text(BANNER_TEXT, timeout=5000)
    expect(page.locator("#slider-hour")).to_be_disabled(timeout=10000)

    # 3. Presentation mode -> HUD & perf & MI panel hidden, permanent banner still visible
    page.click("#btn-presentation")
    expect(page.locator("#control-panel")).to_be_hidden(timeout=5000)
    expect(page.locator("#perf-overlay")).to_be_hidden(timeout=5000)
    expect(page.locator("#simulation-banner")).to_be_visible(timeout=5000)
    expect(page.locator("#simulation-banner")).to_contain_text(BANNER_TEXT, timeout=5000)
    page.click("#btn-exit-presentation")
    expect(page.locator("#control-panel")).to_be_visible(timeout=5000)

    # Restore Free-play
    page.select_option("#mode-select", "free_play")
    expect(page.locator("#mode-badge")).to_contain_text("Free-play", timeout=10000)


def test_high_preset_hidden_until_unlocked_and_auto_disables(demo_page):
    page, _ = demo_page
    expect(page.locator("#opt-quality-preset")).to_be_disabled(timeout=5000)
    expect(page.locator("#opt-high-preset")).to_be_disabled(timeout=5000)
    expect(page.locator("#chk-unlock-high")).not_to_be_checked(timeout=5000)
    page.check("#chk-unlock-high")
    expect(page.locator("#opt-quality-preset")).to_be_enabled(timeout=5000)
    expect(page.locator("#opt-high-preset")).to_be_enabled(timeout=5000)

    for preset_name in ("Quality", "High"):
        page.select_option("#preset-select", preset_name)
        expect(page.locator("#preset-select")).to_have_value(preset_name, timeout=5000)
        page.evaluate(
            "() => { window.__DEMO_CTRL__.frameTimesMs = Array.from({ length: 45 }, () => 40.0); }"
        )
        expect(page.locator("#preset-select")).to_have_value("Balanced", timeout=10000)
        expect(page.locator("#preset-warning")).to_be_visible(timeout=10000)
        warn = page.locator("#preset-warning").inner_text().lower()
        assert preset_name.lower() in warn and "auto-disabled" in warn

    page.uncheck("#chk-unlock-high")
    expect(page.locator("#opt-quality-preset")).to_be_disabled(timeout=5000)
    expect(page.locator("#opt-high-preset")).to_be_disabled(timeout=5000)


def test_bathroom_has_no_devices_and_keeps_last_cue(demo_page):
    page, _ = demo_page
    # Put avatar in Hallway first and wait for backend /api/set_context to persist entryway (frontend sends room="hallway")
    with page.expect_response(
        lambda r: "/api/set_context" in r.url and r.request.method == "POST" and '"hallway"' in (r.request.post_data or ""),
        timeout=10000,
    ):
        page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(1.0, -4.40)")
    expect(page.locator("#cue-room")).to_contain_text("entryway", timeout=10000)
    # Move into Bathroom
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(-2.45, -8.40)")
    expect(page.locator("#room-label")).to_have_text(re.compile(r"^\s*bathroom\s*$", re.I), timeout=10000)
    expect(page.locator("#no-devices-notice")).to_be_visible(timeout=10000)
    expect(page.locator("#no-devices-notice")).to_contain_text(re.compile(r"no devices here", re.I), timeout=5000)
    expect(page.locator("#device-controls")).to_be_hidden(timeout=5000)
    expect(page.locator("#mi-panel")).to_be_hidden(timeout=5000)
    expect(page.locator("#proximity-prompt")).to_be_hidden(timeout=5000)
    expect(page.locator("#cue-room")).to_contain_text("entryway", timeout=10000)


def test_ranked_panel_appears_only_near_devices_and_mi_buttons_work(demo_page):
    page, _ = demo_page
    # 1. Move to West Hallway far from all Hallway devices (> 3.2m from Fan at -1.10)
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(-4.50, -4.40)")
    expect(page.locator("#room-label")).to_contain_text(re.compile(r"hallway", re.I), timeout=10000)
    expect(page.locator("#mi-panel")).to_be_hidden(timeout=5000)
    expect(page.locator("#proximity-prompt")).to_be_hidden(timeout=5000)

    # 2. Try clicking a far device (Bedroom 1 far corner)
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(-2.30, 1.90)")
    expect(page.locator("#room-label")).to_contain_text(re.compile(r"bedroom", re.I), timeout=10000)
    expect(page.locator("#mi-panel")).to_be_hidden(timeout=5000)
    far_ok = page.evaluate(
        "() => window.__DEMO_CTRL__.selectDevice({ roomKey: 'bedroom_1', id: 'lamp', label: 'Bedside Lamp', pos: [-0.98, -2.18] })"
    )
    assert far_ok is False
    expect(page.locator("#mi-panel")).to_be_hidden(timeout=5000)

    # 3. Walk near Bedside Lamp in Bedroom 1 (-1.05, -1.50 -> dist ~0.68m)
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(-1.05, -1.50)")
    expect(page.locator("#proximity-prompt")).to_be_visible(timeout=10000)
    expect(page.locator("#mi-panel")).to_be_hidden(timeout=5000)

    # Open via [E] / nearby button -> Ranked MI Panel appears with 12 commands & 4 MI buttons
    page.click("#btn-open-nearby")
    expect(page.locator("#mi-panel")).to_be_visible(timeout=10000)
    expect(page.locator("#ranked-list li")).to_have_count(12, timeout=10000)
    assert "Left fist = up" in page.locator("#mi-btn-up").inner_text()
    assert "Right fist = down" in page.locator("#mi-btn-down").inner_text()
    assert "Both feet = select" in page.locator("#mi-btn-select").inner_text()
    assert "Both fists = cancel/undo" in page.locator("#mi-btn-undo").inner_text()
    expect(page.locator("#mi-target-cmd")).to_be_visible(timeout=5000)

    # 4. Accuracy slider 25% -> 95% & send a simulated MI press
    page.locator("#slider-accuracy").fill("85")
    page.locator("#slider-accuracy").dispatch_event("input")
    expect(page.locator("#val-accuracy")).to_have_text("85", timeout=5000)

    page.click("#mi-btn-down")
    expect(page.locator("#mi-presses")).to_have_text("1", timeout=10000)
    expect(page.locator("#mi-feedback")).to_contain_text("Sent right_fist", timeout=10000)

    # 5. Walk far away from all room devices -> MI panel automatically hides
    page.evaluate("() => window.__DEMO_CTRL__.placeAvatar(-2.30, 1.90)")
    expect(page.locator("#mi-panel")).to_be_hidden(timeout=10000)

    # 6. Direct 3D canvas mouse click on Bedside Lamp opens #mi-panel via raycasting
    page.evaluate("() => { window.__DEMO_CTRL__.setFixedCamera('bedroom_overview'); window.__DEMO_CTRL__.placeAvatar(-1.05, -1.50, Math.PI * 0.85); }")
    page.wait_for_function(
        "() => window.__DEMO_CTRL__.getDeviceScreenPoint('bedroom_1', 'lamp') !== null",
        timeout=10000,
    )
    _wait_two_frames(page)
    lamp_xy = page.evaluate("() => window.__DEMO_CTRL__.getDeviceScreenPoint('bedroom_1', 'lamp')")
    assert lamp_xy is not None
    with page.expect_response(
        lambda r: "/api/set_context" in r.url and r.request.method == "POST" and "selected_device" in (r.request.post_data or ""),
        timeout=10000,
    ):
        page.mouse.click(lamp_xy[0], lamp_xy[1])
    expect(page.locator("#mi-panel")).to_be_visible(timeout=10000)
    expect(page.locator("#mi-device-title")).to_contain_text("Bedside Lamp", timeout=10000)

    # 7. Switch to Scenario mode -> target command displayed & MI press works
    page.select_option("#mode-select", "scenario")
    expect(page.locator("#mode-badge")).to_contain_text("Scenario", timeout=10000)
    expect(page.locator("#mi-panel")).to_be_visible(timeout=5000)
    page.wait_for_function(
        "() => (document.querySelector('#mi-target-cmd')?.innerText || '').trim().length > 0",
        timeout=10000,
    )
    page.click("#mi-btn-down")
    expect(page.locator("#mi-presses")).to_have_text("1", timeout=10000)
    page.select_option("#mode-select", "free_play")
    expect(page.locator("#mode-badge")).to_contain_text("Free-play", timeout=10000)


def test_step5_wrong_command_undo_and_macro_visuals(demo_page):
    """Wrong decoded/executed command changes wrong 3D device; Undo reverses smoothly; Macro updates house."""
    page, _ = demo_page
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
    page.wait_for_function("() => Boolean(window.__DEMO_CTRL__)", timeout=15000)
    _wait_two_frames(page)

    # Stand near Bedside Lamp in Bedroom 1 and open MI panel
    with page.expect_response(
        lambda r: "/api/set_context" in r.url and r.request.method == "POST" and "selected_device" in (r.request.post_data or ""),
        timeout=10000,
    ):
        page.evaluate("() => { window.__DEMO_CTRL__.placeAvatar(-1.05, -1.50); window.__DEMO_CTRL__.selectNearbyDevice(); }")
    expect(page.locator("#mi-panel")).to_be_visible(timeout=10000)

    # Step cursor cleanly to 'AC/Fan On' then select it -> wrong command turns on Fan & AC (not Lamp)
    names = [item["name"] for item in init_state["ranked_commands"]]
    ac_rank = names.index("AC/Fan On")
    for _ in range(18):
        st = _get_api_state(page)
        nav = st["navigation"]
        if nav["pending_undo"]:
            page.click("#mi-btn-undo")
            _wait_nav_change(page, nav)
        elif nav["pos"] < ac_rank:
            page.click("#mi-btn-down")
            _wait_nav_change(page, nav)
        elif nav["pos"] > ac_rank:
            page.click("#mi-btn-up")
            _wait_nav_change(page, nav)
        else:
            page.click("#mi-btn-select")
            after_sel = _wait_nav_change(page, nav)
            if after_sel["navigation"]["pending_undo"] and after_sel["navigation"]["pending_wrong_cmd"] == "AC/Fan On":
                break

    page.wait_for_function(
        """() => {
            const b = window.__DEMO_CTRL__.deviceState.bedroom_1;
            return b.fanOn === true && b.acOn === true && b.lampLevel === 0.0 && b.fanVel > 0.2;
        }""",
        timeout=10000,
    )
    expect(page.locator("#mi-mismatch-alert")).to_be_visible(timeout=10000)
    expect(page.locator("#mi-mismatch-alert")).to_contain_text("Intended:", timeout=5000)
    expect(page.locator("#mi-mismatch-alert")).to_contain_text("Executed:", timeout=5000)

    # Undo reverses wrong device targets while fan coasts smoothly from in-flight speed
    for _ in range(5):
        st_prev = _get_api_state(page)
        page.click("#mi-btn-undo")
        st_u = _wait_nav_change(page, st_prev["navigation"])
        if not st_u["navigation"]["pending_undo"]:
            break
    page.wait_for_function(
        """() => {
            const b = window.__DEMO_CTRL__.deviceState.bedroom_1;
            return b.fanOn === false && b.acOn === false;
        }""",
        timeout=10000,
    )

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
    page.wait_for_function("() => Boolean(window.__DEMO_CTRL__)", timeout=15000)
    _wait_two_frames(page)
    with page.expect_response(
        lambda r: "/api/set_context" in r.url and r.request.method == "POST" and "selected_device" in (r.request.post_data or ""),
        timeout=10000,
    ):
        page.evaluate("() => { window.__DEMO_CTRL__.placeAvatar(-1.05, -1.50); window.__DEMO_CTRL__.selectNearbyDevice(); }")
    expect(page.locator("#mi-panel")).to_be_visible(timeout=10000)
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
    _wait_target_command(page, "Sleep")

    sleep_rank = [item["name"] for item in _get_api_state(page)["ranked_commands"]].index("Sleep")
    for _ in range(18):
        st = _get_api_state(page)
        nav = st["navigation"]
        if nav["completed"] or nav["episode_finished"]:
            break
        if nav["pending_undo"]:
            page.click("#mi-btn-undo")
        elif nav["pos"] < sleep_rank:
            page.click("#mi-btn-down")
        elif nav["pos"] > sleep_rank:
            page.click("#mi-btn-up")
        else:
            page.click("#mi-btn-select")
        _wait_nav_change(page, nav)

    final_st = _get_api_state(page)
    assert final_st["navigation"]["completed"] is True
    page.wait_for_function(
        """() => {
            const d = window.__DEMO_CTRL__.deviceState;
            return (
                d.bedroom_1.lampLevel === 0.0 &&
                d.bedroom_1.curtainsOpen === 0.0 &&
                d.bedroom_2.curtainsOpen === 0.0 &&
                d.bedroom_1.acOn === true &&
                d.living_room.tvOn === false &&
                d.hallway.doorLocked === true
            );
        }""",
        timeout=10000,
    )


def test_step6_cue_bars_counters_logs_and_csv_header(demo_page):
    """Side panel shows 7 cue-reliability bars, counters, logs, and CSV export with non-paper header."""
    page, _ = demo_page
    expect(page.locator("#cue-bars-wrap .cue-bar-row")).to_have_count(7, timeout=10000)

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
    page.wait_for_function("() => Boolean(window.__DEMO_CTRL__)", timeout=15000)
    _wait_two_frames(page)
    page.evaluate("() => { window.__DEMO_CTRL__.placeAvatar(-1.05, -1.50); window.__DEMO_CTRL__.selectNearbyDevice(); }")
    expect(page.locator("#mi-panel")).to_be_visible(timeout=10000)

    saw_mismatch = False
    for _ in range(12):
        prev_nav = _get_api_state(page)["navigation"]
        page.click("#mi-btn-down")
        st = _wait_nav_change(page, prev_nav)
        if page.locator("#mi-mismatch-alert").is_visible():
            txt = page.locator("#mi-mismatch-alert").inner_text()
            if "Intended:" in txt and "Executed:" in txt:
                saw_mismatch = True
                break
        if st["navigation"]["episode_finished"]:
            break
    assert saw_mismatch

    # Verify session telemetry, cue bars, logs, and CSV export payload (telemetry updates at ~4 Hz)
    page.wait_for_function(
        "() => parseInt((document.querySelector('#stat-presses')?.innerText || '0').split('/')[0], 10) >= 1",
        timeout=10000,
    )
    page.wait_for_function(
        "() => document.querySelectorAll('#session-log-list li').length >= 1",
        timeout=10000,
    )
    csv_text = page.evaluate("async () => await (await fetch('/api/export_csv')).text()")
    lines = csv_text.splitlines()
    assert lines[0].startswith("# demo session, not paper results")
    assert "seed" in lines[1] and "mode" in lines[1]
    assert ",scenario," in csv_text


def test_step7_comparison_modal_runs_5_strategies_with_label(demo_page):
    """Comparison modal runs batch 5-strategy evaluator and shows 'demo runs, not paper results'."""
    page, _ = demo_page
    page.click("#btn-open-comparison")
    expect(page.locator("#comparison-modal")).to_be_visible(timeout=5000)
    expect(page.locator("#cmp-demo-label")).to_contain_text("demo runs, not paper results", timeout=5000)

    page.fill("#cmp-seed", "42")
    page.fill("#cmp-episodes", "20")
    page.click("#btn-run-comparison")
    page.wait_for_selector("#cmp-table-body tr:nth-child(5)", timeout=15000)
    table_text = page.locator("#cmp-table-body").inner_text()
    for expected in ("Fixed Menu", "Device State Only", "Fixed Equal Weights", "Learned Multi-Cue", "Oracle"):
        assert expected in table_text
    expect(page.locator("#opt-quality-preset")).to_be_disabled(timeout=5000)
    expect(page.locator("#opt-high-preset")).to_be_disabled(timeout=5000)
    assert "Quality" in page.locator("#preset-select").inner_text()

    page.click("#btn-close-comparison")
    expect(page.locator("#comparison-modal")).to_be_hidden(timeout=5000)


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

    expect(err_page.locator("#simulation-banner")).to_be_visible(timeout=5000)
    expect(err_page.locator("#loading-overlay")).to_be_visible(timeout=5000)
    expect(err_page.locator("#loading-title")).to_contain_text("3D Demo Assets Not Found", timeout=5000)
    help_txt = err_page.locator("#loading-help").inner_text()
    assert "bci-demo-assets-v1.zip" in help_txt
    assert "Blender" in help_txt
    assert err_list == []
    err_page.close()
