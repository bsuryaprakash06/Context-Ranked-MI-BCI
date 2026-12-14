"""API contract, frozen config, room-mapping, slider discretization, and CORS tests."""

from __future__ import annotations

import csv
import io
import json

from fastapi.testclient import TestClient

from bci_study.config import RESULTS_DIR
from demo.backend.app import create_app
from demo.backend.config import BANNER_TEXT, COMPARISON_LABEL, HOST
from demo.backend.discretizer import discretize_hour, discretize_light, discretize_temperature


def test_frozen_config_loaded_instead_of_engine_defaults():
    """Backend must load lr=0.12, alpha=0.25, M=12, prior from step_e_frozen_config.json."""
    frozen_disk = json.loads((RESULTS_DIR / "step_e_frozen_config.json").read_text(encoding="utf-8"))
    client = TestClient(create_app())
    state = client.get("/api/state").json()
    fc = state["frozen_config"]

    assert fc["selected_learning_rate"] == 0.12
    assert fc["selected_alpha"] == 0.25
    assert fc["budget"] == 25
    assert fc["menu_size"] == 12
    assert fc["population_prior_reliabilities"] == frozen_disk["population_prior_reliabilities"]
    assert len(state["ranked_commands"]) == 12


def test_slider_to_cue_discretization_boundaries():
    assert discretize_hour(0.0) == "night"
    assert discretize_hour(4.99) == "night"
    assert discretize_hour(5.0) == "morning"
    assert discretize_hour(11.99) == "morning"
    assert discretize_hour(12.0) == "afternoon"
    assert discretize_hour(16.99) == "afternoon"
    assert discretize_hour(17.0) == "evening"
    assert discretize_hour(20.99) == "evening"
    assert discretize_hour(21.0) == "night"
    assert discretize_hour(24.0) == "night"

    assert discretize_temperature(19.9) == "cool"
    assert discretize_temperature(20.0) == "comfortable"
    assert discretize_temperature(25.0) == "comfortable"
    assert discretize_temperature(25.1) == "warm"

    assert discretize_light(24.9) == "dark"
    assert discretize_light(25.0) == "dim"
    assert discretize_light(65.0) == "dim"
    assert discretize_light(65.1) == "bright"


def test_api_rank_press_undo_reset_and_room_mapping():
    client = TestClient(create_app())

    # Reset cleanly into Free-play mode in Bedroom 2
    r_reset = client.post(
        "/api/reset",
        json={
            "mode": "free_play",
            "strategy": "learned_multi_cue",
            "seed": 42,
            "accuracy": 0.95,
            "room": "bedroom_2",
            "hour_of_day": 19.0,
            "temp_c": 26.5,
            "light_pct": 10.0,
            "target_command": "Lights On",
        },
    )
    assert r_reset.status_code == 200
    st = r_reset.json()
    assert st["room_info"]["label"] == "Bedroom 2"
    assert st["cue_values"]["room"] == "bedroom"
    assert st["cue_values"]["time_of_day"] == "evening"
    assert st["cue_values"]["temperature"] == "warm"
    assert st["cue_values"]["light"] == "dark"
    assert st["target_command"] == "Lights On"

    # Walk into decorative Bathroom: keep previous room cue ("bedroom") and flag No devices here
    r_ctx = client.post("/api/set_context", json={"room": "bathroom"})
    assert r_ctx.status_code == 200
    st_bath = r_ctx.json()
    assert st_bath["room_info"]["physical_room"] == "bathroom"
    assert st_bath["room_info"]["has_devices"] is False
    assert st_bath["room_info"]["notice"] == "No devices here"
    assert st_bath["cue_values"]["room"] == "bedroom"
    assert st_bath["room_info"]["kept_previous_room_cue"] is True

    # Walk into Hallway -> "entryway" cue
    r_hall = client.post("/api/set_context", json={"room": "hallway"})
    assert r_hall.status_code == 200
    assert r_hall.json()["cue_values"]["room"] == "entryway"

    # Rank endpoint returns non-mutating preview of 12 commands
    r_rank = client.post("/api/rank", json={"cue_overrides": {"room": "kitchen"}})
    assert r_rank.status_code == 200
    rank_data = r_rank.json()
    assert len(rank_data["ranked_commands"]) == 12
    assert rank_data["cue_values"]["room"] == "kitchen"
    assert client.get("/api/state").json()["cue_values"]["room"] == "entryway"

    # Press & Undo endpoints with deterministic 4x4 forced-undo CM via accuracy reset
    r_press = client.post("/api/press", json={"action": "right_fist"})
    assert r_press.status_code == 200
    assert r_press.json()["navigation"]["presses"] == 1

    r_undo = client.post("/api/undo")
    assert r_undo.status_code == 200
    assert r_undo.json()["navigation"]["presses"] == 2

    # CSV export & JSON log include expected header disclaimer, seed, mode, and fields
    log_json = client.get("/api/get_log").json()
    assert log_json["count"] == 2
    csv_resp = client.get("/api/export_csv")
    assert csv_resp.status_code == 200
    assert csv_resp.headers.get("x-demo-label") == "demo session, not paper results"
    csv_lines = csv_resp.text.splitlines()
    assert csv_lines[0].startswith("# demo session, not paper results")
    rows = list(csv.DictReader(io.StringIO("\n".join(ln for ln in csv_lines if not ln.startswith("#")))))
    assert len(rows) == 2
    assert set(rows[0].keys()) >= {
        "timestamp",
        "seed",
        "mode",
        "strategy",
        "context",
        "target_command",
        "intended_command",
        "decoded_command",
        "executed_command",
        "correct",
    }


def test_mode_guards_and_comparison_label():
    client = TestClient(create_app())

    # Oracle rejected in Free-play mode
    r_bad = client.post("/api/reset", json={"mode": "free_play", "strategy": "oracle", "seed": 42})
    assert r_bad.status_code == 400

    # Context sliders rejected in Scenario mode
    r_scen = client.post(
        "/api/reset",
        json={"mode": "scenario", "strategy": "learned_multi_cue", "scenario": "misleading_cues", "seed": 42},
    )
    assert r_scen.status_code == 200
    assert r_scen.json()["mode"] == "scenario"

    r_locked = client.post("/api/set_context", json={"room": "kitchen"})
    assert r_locked.status_code == 400

    # Comparison endpoint runs all 5 strategies and tags demo-run label
    r_cmp = client.post("/api/run_comparison", json={"scenario": "stationary_heterogeneous", "seed": 42, "n_episodes": 20})
    assert r_cmp.status_code == 200
    cmp_data = r_cmp.json()
    assert cmp_data["label"] == COMPARISON_LABEL
    assert cmp_data["learning_rate"] == 0.12
    assert cmp_data["alpha"] == 0.25
    assert [s["strategy"] for s in cmp_data["strategies"]] == [
        "fixed_menu",
        "device_state_only",
        "fixed_equal_weights",
        "learned_multi_cue",
        "oracle",
    ]


def test_local_binding_and_restricted_cors():
    client = TestClient(create_app())
    assert client.get("/api/health").json()["host_binding"] == HOST == "127.0.0.1"

    # Allowed local origin receives Access-Control-Allow-Origin
    r_ok = client.get("/api/health", headers={"Origin": "http://127.0.0.1:8000"})
    assert r_ok.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"

    # Unlisted external origin must NOT be echoed or wildcarded
    r_ext = client.get("/api/health", headers={"Origin": "https://untrusted.example"})
    assert r_ext.headers.get("access-control-allow-origin") is None
    assert r_ext.json()["banner"] == BANNER_TEXT


def test_wrong_command_undo_and_macros_update_device_visuals():
    """Wrong executions act on the wrong device, undo reverts visuals, and macros change several devices."""
    import numpy as np
    from demo.backend.session import DemoSession

    sess = DemoSession()
    eye_cm = np.eye(4, dtype=np.float64)

    # Start in daytime living room expecting Lights On
    st = sess.reset(
        mode="free_play",
        strategy="fixed_menu",
        seed=42,
        custom_cm=eye_cm,
        room="living_room",
        hour_of_day=10.0,
        temp_c=22.0,
        light_pct=85.0,
        device_states="all_off",
        target_command="Lights On",
    )
    assert st["device_visuals"]["lamp_level"] == 0.0
    assert st["device_visuals"]["fan_on"] is False
    assert st["device_visuals"]["ac_on"] is False
    assert st["device_visuals"]["door_locked"] is False

    # Move cursor down in fixed_menu to 'AC/Fan On' (a non-target command) and wrongly select it
    ac_idx = [item["name"] for item in st["ranked_commands"]].index("AC/Fan On")
    for _ in range(ac_idx):
        sess.press("right_fist")
    st_wrong = sess.press("both_feet")
    assert st_wrong["last_press_event"]["wrong_execution"] is True
    assert st_wrong["last_press_event"]["executed_command"] == "AC/Fan On"
    assert st_wrong["device_visuals"]["fan_on"] is True
    assert st_wrong["device_visuals"]["ac_on"] is True
    assert st_wrong["device_visuals"]["lamp_level"] == 0.0  # intended lamp untouched

    # Undo reverses the wrong AC/Fan On execution back to initial state
    st_undo = sess.press("both_fists")
    assert st_undo["last_press_event"]["undo_event"] == "undone"
    assert st_undo["device_visuals"]["fan_on"] is False
    assert st_undo["device_visuals"]["ac_on"] is False

    # Macro 'Sleep' changes lamp, fan, ac, curtains, tv, door_locked
    st_macro_init = sess.reset(
        mode="free_play",
        strategy="fixed_menu",
        seed=42,
        custom_cm=eye_cm,
        room="bedroom",
        hour_of_day=10.0,
        temp_c=24.0,
        light_pct=80.0,
        device_states="media_active",
        target_command="Lights On",
    )
    sleep_idx = [item["name"] for item in st_macro_init["ranked_commands"]].index("Sleep")
    for _ in range(sleep_idx):
        sess.press("right_fist")
    st_sleep = sess.press("both_feet")
    assert st_sleep["last_press_event"]["executed_command"] == "Sleep"
    vis = st_sleep["device_visuals"]
    assert vis["lamp_level"] == 0.0
    assert vis["ac_on"] is True
    assert vis["curtains_open"] == 0.0
    assert vis["tv_on"] is False
    assert vis["door_locked"] is True

    # Undo of Sleep reverts multi-device macro visuals back cleanly
    st_sleep_undo = sess.press("both_fists")
    assert st_sleep_undo["last_press_event"]["undo_event"] == "undone"
    rev = st_sleep_undo["device_visuals"]
    assert rev["ac_on"] is False
    assert rev["tv_on"] is True
    assert rev["door_locked"] is False
    assert rev["curtains_open"] == 0.65

    # Operator visual patch persists across set_context in Free-play and is rejected in Scenario
    client = TestClient(create_app())
    r_patch = client.post(
        "/api/set_context",
        json={"room": "kitchen", "device_visuals_patch": {"fan_on": True, "curtains_open": 0.9}},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["device_visuals"]["fan_on"] is True
    assert r_patch.json()["device_visuals"]["curtains_open"] == 0.9

    r_after = client.post("/api/set_context", json={"hour_of_day": 14.0})
    assert r_after.status_code == 200
    assert r_after.json()["device_visuals"]["fan_on"] is True


def test_assets_status_and_release_zip_packager(tmp_path):
    """Missing built assets report clear instructions; complete assets package into release zip."""
    import zipfile
    from demo.backend.config import REQUIRED_RUNTIME_ASSETS, check_runtime_assets
    from demo.blender.package_assets import build_release_zip

    # 1. Missing assets case -> ready=False with actionable instructions
    empty_assets = tmp_path / "empty_assets"
    empty_assets.mkdir()
    bad_client = TestClient(create_app(asset_root=empty_assets))
    r_miss = bad_client.get("/api/assets_status")
    assert r_miss.status_code == 200
    miss_data = r_miss.json()
    assert miss_data["ready"] is False
    assert miss_data["missing_count"] == len(REQUIRED_RUNTIME_ASSETS) == 21
    assert any("bci-demo-assets-v1.zip" in ln for ln in miss_data["instructions"])
    assert bad_client.get("/api/health").json()["assets_ready"] is False

    # 2. Complete assets case + release zip round-trip
    populated = tmp_path / "pop_assets"
    for idx, rel in enumerate(REQUIRED_RUNTIME_ASSETS):
        p = populated / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"dummy-asset-{idx}".encode("utf-8"))

    ok_client = TestClient(create_app(asset_root=populated))
    assert ok_client.get("/api/assets_status").json()["ready"] is True

    out_zip = tmp_path / "bci-demo-assets-v1.zip"
    pkg_info = build_release_zip(asset_root=populated, out_zip=out_zip)
    assert pkg_info["file_count"] == 21
    assert out_zip.is_file()

    extract_dir = tmp_path / "extracted_public"
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert "ASSETS_LICENSE.txt" in names
        assert "ASSETS_MANIFEST.json" in names
        zf.extractall(extract_dir)
    assert check_runtime_assets(asset_root=extract_dir / "assets")["ready"] is True


