"""Deterministic operator slider-to-cue discretization and household state helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from bci_study.household_sim import CUE_DOMAINS, CUE_NAMES
from demo.backend.config import ROOM_METADATA

DISCRETIZATION_SPEC: dict[str, Any] = {
    "note": "Demo operator UI choices for interactive sliders; NOT derived from the paper.",
    "time_of_day": {
        "input": "hour_of_day (0.0..24.0)",
        "rules": {
            "morning": "5.0 <= hour < 12.0",
            "afternoon": "12.0 <= hour < 17.0",
            "evening": "17.0 <= hour < 21.0",
            "night": "hour >= 21.0 or hour < 5.0",
        },
    },
    "temperature": {
        "input": "temp_c (15.0..32.0 deg C)",
        "rules": {
            "cool": "temp_c < 20.0",
            "comfortable": "20.0 <= temp_c <= 25.0",
            "warm": "temp_c > 25.0",
        },
    },
    "light": {
        "input": "light_pct (0.0..100.0 %)",
        "rules": {
            "dark": "light_pct < 25.0",
            "dim": "25.0 <= light_pct <= 65.0",
            "bright": "light_pct > 65.0",
        },
    },
    "room": {
        "input": "physical_room",
        "rules": {
            "bedroom": "bedroom",
            "bedroom_2": "bedroom (label: Bedroom 2)",
            "living_room": "living_room",
            "kitchen": "kitchen",
            "hallway": "entryway",
            "bathroom": "decorative (No devices here; keeps last effective room cue)",
        },
    },
}

LAST_COMMAND_CATEGORY_MAP: dict[str, str] = {
    "Comfort": "climate",
    "Sleep": "security_mode",
    "Away": "security_mode",
    "Lights On": "lighting",
    "Lights Off": "lighting",
    "Dim Lights": "lighting",
    "AC/Fan On": "climate",
    "AC/Fan Off": "climate",
    "Temp Up": "climate",
    "Temp Down": "climate",
    "Media Toggle": "media",
    "Lock Doors": "security_mode",
}


@dataclass(frozen=True)
class RoomResolution:
    """Resolved operator room info and effective engine room cue."""

    physical_room: str
    label: str
    effective_room_cue: str
    kept_previous_room_cue: bool
    has_devices: bool
    devices: tuple[str, ...]
    notice: str


def discretize_hour(hour_of_day: float) -> str:
    """Discretize continuous 24h clock slider into CUE_DOMAINS['time_of_day']."""
    if not (0.0 <= hour_of_day <= 24.0):
        raise ValueError(f"hour_of_day must lie in [0, 24], got {hour_of_day}")
    hour = float(hour_of_day) % 24.0
    if 5.0 <= hour < 12.0:
        return "morning"
    if 12.0 <= hour < 17.0:
        return "afternoon"
    if 17.0 <= hour < 21.0:
        return "evening"
    return "night"


def discretize_temperature(temp_c: float) -> str:
    """Discretize indoor temperature slider (deg C) into CUE_DOMAINS['temperature']."""
    temp = float(temp_c)
    if temp < 20.0:
        return "cool"
    if temp <= 25.0:
        return "comfortable"
    return "warm"


def discretize_light(light_pct: float) -> str:
    """Discretize indoor light-level slider (%) into CUE_DOMAINS['light']."""
    if not (0.0 <= light_pct <= 100.0):
        raise ValueError(f"light_pct must lie in [0, 100], got {light_pct}")
    pct = float(light_pct)
    if pct < 25.0:
        return "dark"
    if pct <= 65.0:
        return "dim"
    return "bright"


def resolve_room_cue(physical_room: str, previous_room_cue: str) -> RoomResolution:
    """Map physical house room to engine room cue while keeping last cue in bathroom."""
    if physical_room not in ROOM_METADATA:
        raise ValueError(f"Unknown room '{physical_room}'. Valid: {sorted(ROOM_METADATA)}")
    if previous_room_cue not in CUE_DOMAINS["room"]:
        raise ValueError(f"Invalid previous_room_cue '{previous_room_cue}'.")
    meta = ROOM_METADATA[physical_room]
    if not meta["has_devices"]:
        return RoomResolution(
            physical_room=physical_room,
            label=str(meta["label"]),
            effective_room_cue=previous_room_cue,
            kept_previous_room_cue=True,
            has_devices=False,
            devices=(),
            notice=str(meta["notice"]),
        )
    return RoomResolution(
        physical_room=physical_room,
        label=str(meta["label"]),
        effective_room_cue=str(meta["cue_room"]),
        kept_previous_room_cue=False,
        has_devices=True,
        devices=tuple(meta["devices"]),
        notice="",
    )


def infer_activity_from_context(room_cue: str, time_cue: str, device_states: str) -> str:
    """Derive sensible default activity cue from room/time/device when operator omits activity."""
    if room_cue == "kitchen" and time_cue in ("morning", "afternoon", "evening"):
        return "cooking_active"
    if room_cue == "entryway" or time_cue == "night":
        return "leaving_resting"
    if time_cue == "morning" and room_cue == "bedroom":
        return "waking_up"
    if device_states == "media_active" or room_cue == "living_room":
        return "relaxing"
    return "relaxing"


def build_cue_obs_vector(cue_values: dict[str, str]) -> np.ndarray:
    """Convert symbolic cue value names to integer indices matching household_sim.CUE_DOMAINS."""
    indices = []
    for cue in CUE_NAMES:
        val = cue_values[cue]
        domain = CUE_DOMAINS[cue]
        if val not in domain:
            raise ValueError(f"Invalid value '{val}' for cue '{cue}'; allowed: {domain}")
        indices.append(domain.index(val))
    return np.asarray(indices, dtype=np.int64)


def decode_cue_obs_vector(cue_obs: np.ndarray) -> dict[str, str]:
    """Decode integer cue index vector into human-readable cue labels."""
    return {
        cue: CUE_DOMAINS[cue][int(cue_obs[idx])]
        for idx, cue in enumerate(CUE_NAMES)
    }


def apply_command_to_virtual_devices(
    device_visuals: dict[str, Any],
    cmd_name: str,
) -> tuple[dict[str, Any], str, str]:
    """Update virtual device visual state + derived Free-play device_states and last_command cues."""
    nxt = {
        "lamp_level": float(device_visuals.get("lamp_level", 0.8)),
        "fan_on": bool(device_visuals.get("fan_on", False)),
        "ac_on": bool(device_visuals.get("ac_on", False)),
        "temp_target_c": float(device_visuals.get("temp_target_c", 23.0)),
        "curtains_open": float(device_visuals.get("curtains_open", 0.5)),
        "tv_on": bool(device_visuals.get("tv_on", False)),
        "door_locked": bool(device_visuals.get("door_locked", True)),
    }

    if cmd_name == "Lights On":
        nxt["lamp_level"] = 1.0
    elif cmd_name == "Lights Off":
        nxt["lamp_level"] = 0.0
    elif cmd_name == "Dim Lights":
        nxt["lamp_level"] = 0.3
    elif cmd_name == "AC/Fan On":
        nxt["fan_on"] = True
        nxt["ac_on"] = True
    elif cmd_name == "AC/Fan Off":
        nxt["fan_on"] = False
        nxt["ac_on"] = False
    elif cmd_name == "Temp Up":
        nxt["temp_target_c"] = min(29.0, nxt["temp_target_c"] + 1.5)
        nxt["ac_on"] = True
    elif cmd_name == "Temp Down":
        nxt["temp_target_c"] = max(17.0, nxt["temp_target_c"] - 1.5)
        nxt["ac_on"] = True
    elif cmd_name == "Media Toggle":
        nxt["tv_on"] = not nxt["tv_on"]
    elif cmd_name == "Lock Doors":
        nxt["door_locked"] = True
    elif cmd_name == "Comfort":
        nxt["lamp_level"] = 0.65
        nxt["fan_on"] = False
        nxt["ac_on"] = True
        nxt["temp_target_c"] = 22.5
        nxt["curtains_open"] = 0.7
    elif cmd_name == "Sleep":
        nxt["lamp_level"] = 0.0
        nxt["fan_on"] = False
        nxt["ac_on"] = True
        nxt["temp_target_c"] = 21.5
        nxt["curtains_open"] = 0.0
        nxt["tv_on"] = False
        nxt["door_locked"] = True
    elif cmd_name == "Away":
        nxt["lamp_level"] = 0.0
        nxt["fan_on"] = False
        nxt["ac_on"] = False
        nxt["curtains_open"] = 0.0
        nxt["tv_on"] = False
        nxt["door_locked"] = True

    if nxt["tv_on"]:
        dev_cue = "media_active"
    elif nxt["ac_on"] or nxt["fan_on"]:
        dev_cue = "climate_high"
    elif nxt["lamp_level"] > 0.05:
        dev_cue = "lights_active"
    else:
        dev_cue = "all_off"

    last_cmd_cue = LAST_COMMAND_CATEGORY_MAP.get(cmd_name, "none")
    return nxt, dev_cue, last_cmd_cue
