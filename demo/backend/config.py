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
