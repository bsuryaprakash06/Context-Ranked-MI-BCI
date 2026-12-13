"""Safety guard tests: immutable results/ directory and permanent honesty banner."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from bci_study.config import RESULTS_DIR
from demo.backend.app import create_app
from demo.backend.config import BANNER_TEXT


def _snapshot_results(root: Path) -> dict[str, tuple[int, str]]:
    snap: dict[str, tuple[int, str]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            snap[p.relative_to(root).as_posix()] = (p.stat().st_size, h)
    return snap


def test_demo_never_writes_to_results_dir():
    """Full lifecycle (reset, set_context, press, undo, run_comparison, export_csv) leaves results/ untouched."""
    before = _snapshot_results(RESULTS_DIR)

    client = TestClient(create_app())
    client.post("/api/reset", json={"mode": "free_play", "strategy": "learned_multi_cue", "seed": 42, "accuracy": 0.6})
    client.post("/api/set_context", json={"room": "living_room", "hour_of_day": 20.0, "temp_c": 26.0, "light_pct": 30.0})
    client.post("/api/press", json={"action": "right_fist"})
    client.post("/api/undo")
    client.post("/api/run_comparison", json={"scenario": "stationary_heterogeneous", "seed": 42, "n_episodes": 30})
    csv_resp = client.get("/api/export_csv")
    assert csv_resp.status_code == 200

    after = _snapshot_results(RESULTS_DIR)
    assert after == before


def test_permanent_banner_text_present_in_page_and_api():
    """Exact mandatory disclaimer banner must exist on served page and health endpoint."""
    client = TestClient(create_app())
    page = client.get("/")
    assert page.status_code == 200
    assert BANNER_TEXT in page.text

    health = client.get("/api/health").json()
    assert health["banner"] == BANNER_TEXT

    state = client.get("/api/state").json()
    assert state["banner"] == BANNER_TEXT
