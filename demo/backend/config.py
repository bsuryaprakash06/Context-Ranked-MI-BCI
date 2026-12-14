"""Configuration, honesty constants, room mappings, and frozen Step E config loader."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bci_study.config import RESULTS_DIR
from bci_study.context_engine import ContextEngineConfig
from bci_study.household_sim import CUE_NAMES

WORKING_TITLE = "Context-Ranked Motor-Imagery Smart-Home Demo (simulated)"
BANNER_TEXT = "Simulated decoder and households. Not a real BCI. No patient data."
COMPARISON_LABEL = "demo runs, not paper results"
CSV_SESSION_LABEL = "demo session, not paper results"

HOST = "127.0.0.1"
DEFAULT_PORT = 8000
ALLOWED_CORS_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
)

DEMO_DIR = PROJECT_ROOT / "demo"
FROZEN_CONFIG_PATH = RESULTS_DIR / "step_e_frozen_config.json"
SPLITS_PATH = RESULTS_DIR / "subject_splits.json"
DEFAULT_DEMO_MENU_SIZE = 12
RELEASE_ZIP_NAME = "bci-demo-assets-v1.zip"

REQUIRED_RUNTIME_ASSETS: tuple[str, ...] = (
    "avatar.glb",
    "shared_exterior.glb",
    "bedroom_1.glb",
    "living_room.glb",
    "kitchen.glb",
    "hallway.glb",
    "bathroom.glb",
    "bedroom_2.glb",
    "env/small_empty_room_3_1k.hdr",
    "baked/lm_bedroom_day.png",
    "baked/lm_bedroom_night.png",
    "baked/lm_living_day.png",
    "baked/lm_living_night.png",
    "baked/lm_kitchen_day.png",
    "baked/lm_kitchen_night.png",
    "baked/lm_hallway_day.png",
    "baked/lm_hallway_night.png",
    "baked/lm_bathroom_day.png",
    "baked/lm_bathroom_night.png",
    "baked/lm_bedroom2_day.png",
    "baked/lm_bedroom2_night.png",
)


def check_runtime_assets(asset_root: Path | None = None) -> dict[str, Any]:
    """Verify whether all built 3D GLBs, baked lightmaps, and HDRI exist for rendering."""
    dist_index = DEMO_DIR / "frontend" / "dist" / "index.html"
    dist_assets = DEMO_DIR / "frontend" / "dist" / "assets"
    public_assets = DEMO_DIR / "frontend" / "public" / "assets"

    if asset_root is not None:
        active_root = Path(asset_root)
        serving_mode = "custom"
    elif dist_index.is_file():
        active_root = dist_assets
        serving_mode = "dist"
    else:
        active_root = public_assets
        serving_mode = "public"

    missing = [rel for rel in REQUIRED_RUNTIME_ASSETS if not (active_root / rel).is_file()]
    public_ready = all((public_assets / rel).is_file() for rel in REQUIRED_RUNTIME_ASSETS)
    dist_ready = all((dist_assets / rel).is_file() for rel in REQUIRED_RUNTIME_ASSETS)

    instructions = [
        f"Option 1 (Release Zip): Extract {RELEASE_ZIP_NAME} into demo/frontend/public/ so assets/ matches demo/ASSETS.md, then run `npm --prefix demo/frontend run build`.",
        "Option 2 (Rebuild locally in Blender 5.1+): Run `blender -b -P demo/blender/fetch_assets.py`, `build_house.py`, `build_avatar.py`, then `npm --prefix demo/frontend run build`.",
        "Restart `python demo/run_demo.py` and reload http://127.0.0.1:8000/ (see demo/README.md).",
    ]
    if public_ready and serving_mode == "dist" and missing:
        instructions.insert(
            0,
            "Assets already exist under demo/frontend/public/assets/ — run `npm --prefix demo/frontend run build` to copy them into dist/assets/.",
        )

    return {
        "ready": len(missing) == 0,
        "serving_mode": serving_mode,
        "active_root": str(active_root.relative_to(PROJECT_ROOT)) if active_root.is_relative_to(PROJECT_ROOT) else str(active_root),
        "total_required": len(REQUIRED_RUNTIME_ASSETS),
        "missing_count": len(missing),
        "missing": missing,
        "public_assets_present": public_ready,
        "dist_assets_present": dist_ready,
        "release_zip_name": RELEASE_ZIP_NAME,
        "instructions": instructions,
    }

# Operator physical-room -> context-engine room cue mapping.
# Bathroom is decorative: has_devices=False and retains previous effective room cue.
ROOM_METADATA: dict[str, dict[str, Any]] = {
    "bedroom": {
        "label": "Bedroom 1",
        "cue_room": "bedroom",
        "has_devices": True,
        "devices": ("lamp", "fan", "ac", "curtains"),
        "notice": "",
    },
    "bedroom_2": {
        "label": "Bedroom 2",
        "cue_room": "bedroom",
        "has_devices": True,
        "devices": ("lamp", "fan", "curtains"),
        "notice": "",
    },
    "living_room": {
        "label": "Living Room",
        "cue_room": "living_room",
        "has_devices": True,
        "devices": ("lamp", "fan", "ac", "curtains", "tv"),
        "notice": "",
    },
    "kitchen": {
        "label": "Kitchen",
        "cue_room": "kitchen",
        "has_devices": True,
        "devices": ("lamp", "fan"),
        "notice": "",
    },
    "hallway": {
        "label": "Hallway",
        "cue_room": "entryway",
        "has_devices": True,
        "devices": ("lamp", "door_lock"),
        "notice": "",
    },
    "bathroom": {
        "label": "Bathroom",
        "cue_room": None,
        "has_devices": False,
        "devices": (),
        "notice": "No devices here",
    },
}

DEVICE_DEFAULT_TARGETS: dict[str, str] = {
    "lamp": "Lights On",
    "fan": "AC/Fan On",
    "ac": "Temp Down",
    "curtains": "Sleep",
    "tv": "Media Toggle",
    "door_lock": "Lock Doors",
}


@dataclass(frozen=True)
class FrozenStudyConfig:
    """Hyperparameters and population prior loaded strictly from results/step_e_frozen_config.json."""

    selected_alpha: float
    selected_learning_rate: float
    budget: int
    menu_size: int
    n_episodes: int
    population_prior_reliabilities: tuple[float, ...]
    cue_names: tuple[str, ...]

    def to_engine_config(self, use_population_prior: bool = True) -> ContextEngineConfig:
        """Build ContextEngineConfig matching frozen Step E settings (never defaults)."""
        return ContextEngineConfig(
            learning_rate=self.selected_learning_rate,
            use_population_prior=use_population_prior,
        )


def load_frozen_config(path: Path = FROZEN_CONFIG_PATH) -> FrozenStudyConfig:
    """Load and validate frozen Step E hyperparameters from saved results."""
    data = json.loads(path.read_text(encoding="utf-8"))
    cue_names = tuple(data["cue_names"])
    if cue_names != CUE_NAMES:
        raise ValueError(f"Frozen config cue_names {cue_names} do not match CUE_NAMES {CUE_NAMES}.")
    prior = tuple(float(x) for x in data["population_prior_reliabilities"])
    if len(prior) != len(CUE_NAMES):
        raise ValueError(f"Expected {len(CUE_NAMES)} prior reliabilities, got {len(prior)}.")
    menu_size = int(data["menu_size"])
    if menu_size != DEFAULT_DEMO_MENU_SIZE:
        raise ValueError(f"Demo requires default M={DEFAULT_DEMO_MENU_SIZE}, found {menu_size}.")
    return FrozenStudyConfig(
        selected_alpha=float(data["selected_alpha"]),
        selected_learning_rate=float(data["selected_learning_rate"]),
        budget=int(data["budget"]),
        menu_size=menu_size,
        n_episodes=int(data["n_episodes"]),
        population_prior_reliabilities=prior,
        cue_names=cue_names,
    )
