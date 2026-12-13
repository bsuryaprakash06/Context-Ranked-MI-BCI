"""Interactive session manager strictly reusing src/bci_study engines and simulators."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from bci_study.config import CLASS_NAMES, MASTER_SEED, NAVIGATION_MAP
from bci_study.context_engine import OnlineContextRanker, STRATEGIES
from bci_study.household_sim import (
    CUE_DOMAINS,
    CUE_NAMES,
    CommandSpec,
    HouseholdScenarioConfig,
    build_cue_likelihood_tables,
    get_commands,
    simulate_household,
)
from bci_study.mi_display_eval import (
    build_smoothed_confusion_matrix,
    confusion_from_oof,
    evaluate_subject_on_household,
    uniform_accuracy_cm,
)
from demo.backend.config import (
    BANNER_TEXT,
    COMPARISON_LABEL,
    CSV_SESSION_LABEL,
    DEVICE_DEFAULT_TARGETS,
    RESULTS_DIR,
    ROOM_METADATA,
    SPLITS_PATH,
    WORKING_TITLE,
    FrozenStudyConfig,
    load_frozen_config,
)
from demo.backend.discretizer import (
    DISCRETIZATION_SPEC,
    RoomResolution,
    apply_command_to_virtual_devices,
    build_cue_obs_vector,
    decode_cue_obs_vector,
    discretize_hour,
    discretize_light,
    discretize_temperature,
    infer_activity_from_context,
    resolve_room_cue,
)

ACTION_ALIAS_TO_IDX: dict[str, int] = {
    "left_fist": 0,
    "up": 0,
    "right_fist": 1,
    "down": 1,
    "both_fists": 2,
    "cancel_undo": 2,
    "undo": 2,
    "cancel": 2,
    "both_feet": 3,
    "select": 3,
}

REPRESENTATIVE_HOUR: dict[str, float] = {
    "morning": 8.5,
    "afternoon": 14.5,
    "evening": 19.0,
    "night": 22.5,
}
REPRESENTATIVE_TEMP: dict[str, float] = {
    "cool": 18.0,
    "comfortable": 22.5,
    "warm": 27.5,
}
REPRESENTATIVE_LIGHT: dict[str, float] = {
    "dark": 10.0,
    "dim": 45.0,
    "bright": 85.0,
}
CUE_ROOM_TO_PHYSICAL: dict[str, str] = {
    "bedroom": "bedroom",
    "living_room": "living_room",
    "kitchen": "kitchen",
    "entryway": "hallway",
}

VALID_SCENARIOS: tuple[str, ...] = (
    "stationary_heterogeneous",
    "abrupt_drift",
    "gradual_drift",
    "misleading_cues",
    "uniform_cues",
    "very_noisy_home",
)

MODE_LABELS: dict[str, str] = {
    "scenario": "Scenario mode (simulated household)",
    "free_play": "Free-play mode (operator-set context, exploratory)",
}


class DemoStateError(ValueError):
    """Domain error mapped cleanly to HTTP 400 responses."""


def _load_test_subject_ids() -> set[int]:
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    return {int(sid) for sid in splits["test_subjects"]}


def _load_heldout_subject_counts(subject_id: int) -> np.ndarray:
    """Load confusion counts strictly for held-out test subjects (never Dev subjects).

    Note: Development subjects (N_dev = 32) were used to select/calibrate the MI decoder
    and tune context-engine hyperparameters (lr, alpha, prior), so exposing them here
    would leak development-cohort performance into interactive evaluation/replay.
    """
    test_ids = _load_test_subject_ids()
    if subject_id not in test_ids:
        raise DemoStateError(
            f"Subject S{subject_id:03d} is not in held-out test_subjects (N=73). "
            "Dev subjects used for selection/tuning are strictly forbidden."
        )
    oof_path = RESULTS_DIR / "step_e_test_decoder_oof.npz"
    if not oof_path.exists():
        raise DemoStateError(
            f"Held-out OOF file {oof_path.name} is not present locally; use uniform accuracy or provide CM counts."
        )
    oof = np.load(oof_path)
    yt = oof[f"S{subject_id:03d}__4class__y_true"]
    yp = oof[f"S{subject_id:03d}__4class__y_pred"]
    stats = confusion_from_oof(subject_id, yt, yp, alpha=load_frozen_config().selected_alpha)
    return stats.counts


def _decode_from_cdf(cm: np.ndarray, intended_idx: int, u: float) -> int:
    """Sample class from smoothed 4x4 confusion row identically to mi_display_eval."""
    row = cm[intended_idx]
    t0 = float(row[0])
    t1 = t0 + float(row[1])
    t2 = t1 + float(row[2])
    if u < t0:
        return 0
    if u < t1:
        return 1
    if u < t2:
        return 2
    return 3


def _cue_scores_for_display(ranker: OnlineContextRanker, cue_obs: np.ndarray, hh: HouseholdScenarioConfig | None, trial_idx: int) -> np.ndarray:
    """Compute exact engine ranking score array matching OnlineContextRanker.rank_commands."""
    if ranker.strategy == "fixed_menu":
        return np.linspace(1.0, 0.0, ranker.n_commands, endpoint=False)
    if ranker.strategy == "device_state_only":
        v = int(cue_obs[ranker.dev_cue_idx])
        return ranker._log_info_list[ranker.dev_cue_idx][:, v].copy()
    if ranker.strategy == "fixed_equal_weights":
        scores = np.zeros(ranker.n_commands, dtype=np.float64)
        for c_idx in range(len(CUE_NAMES)):
            scores += ranker._log_info_list[c_idx][:, int(cue_obs[c_idx])]
        return scores
    if ranker.strategy == "learned_multi_cue":
        scores = np.zeros(ranker.n_commands, dtype=np.float64)
        for c_idx in range(len(CUE_NAMES)):
            v = int(cue_obs[c_idx])
            r = float(ranker.reliabilities[c_idx])
            p_mix = r * ranker._info_list[c_idx][:, v] + (1.0 - r) * ranker._marg_list[c_idx][v]
            scores += np.log(np.maximum(p_mix, 1e-12))
        return scores
    if ranker.strategy == "oracle":
        from bci_study.household_sim import oracle_cue_log_likelihoods
        assert hh is not None
        return oracle_cue_log_likelihoods(hh, trial_idx, ranker.info_tables, ranker.anti_tables)
    raise ValueError(f"Unhandled strategy: {ranker.strategy}")


class DemoSession:
    """Stateful local demo controller backed strictly by bci_study components."""

    def __init__(self, frozen_cfg: FrozenStudyConfig | None = None) -> None:
        self.frozen: FrozenStudyConfig = frozen_cfg if frozen_cfg is not None else load_frozen_config()
        self.commands: list[CommandSpec] = get_commands(self.frozen.menu_size)
        self.cmd_names: list[str] = [c.name for c in self.commands]
        self.tables = build_cue_likelihood_tables(self.commands)
        self.prior_reliabilities = np.asarray(self.frozen.population_prior_reliabilities, dtype=np.float64)
        self.engine_cfg = self.frozen.to_engine_config(use_population_prior=True)

        self.reset(
            mode="free_play",
            strategy="learned_multi_cue",
            scenario="stationary_heterogeneous",
            seed=MASTER_SEED,
            accuracy=0.4035,
            target_command="Sleep",
        )

    def reset(
        self,
        *,
        mode: str = "free_play",
        strategy: str = "learned_multi_cue",
        scenario: str = "stationary_heterogeneous",
        household_id: int = 0,
        household_seed: int = 5042,
        seed: int = MASTER_SEED,
        n_episodes: int | None = None,
        accuracy: float = 0.4035,
        subject_id: int | None = None,
        cm_counts: np.ndarray | None = None,
        custom_cm: np.ndarray | None = None,
        target_command: str | None = None,
        room: str = "bedroom",
        hour_of_day: float = 22.5,
        temp_c: float = 23.0,
        light_pct: float = 70.0,
        device_states: str = "lights_active",
        activity: str | None = None,
        last_command: str = "lighting",
    ) -> dict[str, Any]:
        """Reset engine, household, confusion matrix, logs, and RNG with explicit fixed seed."""
        if mode not in MODE_LABELS:
            raise DemoStateError(f"Unknown mode '{mode}'. Expected one of {tuple(MODE_LABELS)}.")
        if strategy not in STRATEGIES:
            raise DemoStateError(f"Unknown strategy '{strategy}'. Expected one of {STRATEGIES}.")
        if mode == "free_play" and strategy == "oracle":
            raise DemoStateError(
                "Oracle strategy is only supported in Scenario mode because it requires ground-truth household weights."
            )
        if scenario not in VALID_SCENARIOS:
            raise DemoStateError(f"Unknown scenario '{scenario}'. Expected one of {VALID_SCENARIOS}.")
        if custom_cm is None and cm_counts is None and subject_id is None and not (0.25 <= accuracy <= 0.95):
            raise DemoStateError(f"Decoder accuracy slider must lie in [0.25, 0.95], got {accuracy}.")

        self.mode = mode
        self.strategy = strategy
        self.scenario = scenario
        self.household_id = int(household_id)
        self.household_seed = int(household_seed)
        self.seed = int(seed)
        self.n_episodes = int(self.frozen.n_episodes if n_episodes is None else n_episodes)
        if self.n_episodes < 1:
            raise DemoStateError(f"n_episodes must be >= 1, got {self.n_episodes}.")
        self.budget = int(self.frozen.budget)
        self.accuracy = float(accuracy)
        self.subject_id = subject_id

        if custom_cm is not None:
            cm = np.asarray(custom_cm, dtype=np.float64)
            if cm.shape != (4, 4):
                raise DemoStateError(f"custom_cm must have shape (4, 4), got {cm.shape}.")
            self.cm = cm / cm.sum(axis=1, keepdims=True)
            self.cm_counts: np.ndarray | None = None
            self.cm_source = "custom"
        elif cm_counts is not None:
            counts = np.asarray(cm_counts, dtype=np.int64)
            if counts.shape != (4, 4):
                raise DemoStateError(f"cm_counts must have shape (4, 4), got {counts.shape}.")
            self.cm_counts = counts
            self.cm = build_smoothed_confusion_matrix(counts, alpha=self.frozen.selected_alpha)
            self.cm_source = "empirical_counts"
            self.accuracy = float(np.trace(counts) / np.maximum(counts.sum(), 1))
        elif subject_id is not None:
            counts = _load_heldout_subject_counts(int(subject_id))
            self.cm_counts = counts
            self.cm = build_smoothed_confusion_matrix(counts, alpha=self.frozen.selected_alpha)
            self.cm_source = f"heldout_subject_S{int(subject_id):03d}"
            self.accuracy = float(np.trace(counts) / np.maximum(counts.sum(), 1))
        else:
            self.cm_counts = None
            self.cm = uniform_accuracy_cm(self.accuracy)
            self.cm_source = "uniform_slider"

        self.rng = np.random.default_rng(self.seed)
        self.ranker = OnlineContextRanker(
            strategy=self.strategy,
            commands=self.commands,
            cfg=self.engine_cfg,
            prior_reliabilities=self.prior_reliabilities,
            tables=self.tables,
        )

        self.total_presses = 0
        self.total_wrong_executions = 0
        self.total_undone_executions = 0
        self.total_completed_episodes = 0
        self.episode_history: list[dict[str, Any]] = []
        self.undo_history: list[dict[str, Any]] = []
        self.session_log: list[dict[str, Any]] = []
        self.last_press_event: dict[str, Any] | None = None
        self.last_comparison: dict[str, Any] | None = None

        self.device_visuals: dict[str, Any] = {
            "lamp_level": 0.9 if device_states == "lights_active" else 0.0,
            "fan_on": device_states == "climate_high",
            "ac_on": device_states == "climate_high",
            "temp_target_c": float(temp_c),
            "curtains_open": 0.65 if hour_of_day < 20.0 and hour_of_day >= 6.0 else 0.1,
            "tv_on": device_states == "media_active",
            "door_locked": bool(hour_of_day >= 20.0 or hour_of_day < 6.0),
        }
        self._saved_visuals_before_wrong: dict[str, Any] | None = None

        self.episode_idx = 0
        if self.mode == "scenario":
            self.hh: HouseholdScenarioConfig | None = simulate_household(
                household_id=self.household_id,
                scenario=self.scenario,
                n_episodes=self.n_episodes,
                menu_size=self.frozen.menu_size,
                n_noisy_cues=4,
                seed=self.household_seed,
            )
            self.effective_room_cue = "bedroom"
            self.room_res = resolve_room_cue("bedroom", self.effective_room_cue)
            self.hour_of_day = 22.5
            self.temp_c = 23.0
            self.light_pct = 70.0
            self.device_states_cue = "lights_active"
            self.activity_cue = "leaving_resting"
            self.last_command_cue = "lighting"
            self.target_cmd_idx = 0
        else:
            self.hh = None
            res = resolve_room_cue(room, "bedroom")
            if not res.has_devices:
                raise DemoStateError("Initial room cannot be decorative bathroom without prior room cue.")
            self.room_res = res
            self.effective_room_cue = res.effective_room_cue
            self.hour_of_day = float(hour_of_day)
            self.temp_c = float(temp_c)
            self.light_pct = float(light_pct)
            self.device_states_cue = device_states
            self.last_command_cue = last_command
            self.activity_cue = (
                activity
                if activity is not None
                else infer_activity_from_context(
                    self.effective_room_cue,
                    discretize_hour(self.hour_of_day),
                    self.device_states_cue,
                )
            )
            self.target_cmd_idx = self._resolve_command_index(target_command or "Sleep")

        self._begin_episode()
        return self.get_state()

    def _resolve_command_index(self, name: str) -> int:
        if name not in self.cmd_names:
            raise DemoStateError(f"Unknown command '{name}'. Available M=12 commands: {self.cmd_names}")
        return self.cmd_names.index(name)

    def _sync_freeplay_cues(self) -> None:
        self.cue_values = {
            "room": self.effective_room_cue,
            "time_of_day": discretize_hour(self.hour_of_day),
            "device_states": self.device_states_cue,
            "activity": self.activity_cue,
            "light": discretize_light(self.light_pct),
            "temperature": discretize_temperature(self.temp_c),
            "last_command": self.last_command_cue,
        }
        self.cue_obs = build_cue_obs_vector(self.cue_values)

    def _refresh_ranking(self) -> None:
        hh_arg = self.hh if self.mode == "scenario" else None
        self.current_ranking = self.ranker.rank_commands(
            self.cue_obs,
            hh=hh_arg,
            trial_idx=self.episode_idx,
        )
        self.current_scores = _cue_scores_for_display(
            self.ranker,
            self.cue_obs,
            hh=hh_arg,
            trial_idx=self.episode_idx,
        )
        self.target_rank = self.ranker.target_rank(
            self.cue_obs,
            self.target_cmd_idx,
            hh=hh_arg,
            trial_idx=self.episode_idx,
        )

    def _begin_episode(self) -> None:
        self.pos = 0
        self.pending_undo = False
        self.pending_wrong_cmd: str | None = None
        self.presses = 0
        self.wrong_executions = 0
        self.undone_executions = 0
        self.completed = False
        self.episode_finished = False
        self._saved_visuals_before_wrong = None
        # Draw all `budget` step uniforms up front identically to navigate_menu_episode.
        self._episode_u: list[float] = self.rng.random(self.budget).tolist()

        if self.mode == "scenario":
            assert self.hh is not None
            if self.episode_idx >= len(self.hh.true_intents):
                raise DemoStateError(
                    f"Episode index {self.episode_idx} reached n_episodes={len(self.hh.true_intents)}; reset to restart."
                )
            self.cue_obs = self.hh.cue_observations[self.episode_idx].copy()
            self.cue_values = decode_cue_obs_vector(self.cue_obs)
            self.target_cmd_idx = int(self.hh.true_intents[self.episode_idx])
            phys_room = CUE_ROOM_TO_PHYSICAL[self.cue_values["room"]]
            self.effective_room_cue = self.cue_values["room"]
            self.room_res = resolve_room_cue(phys_room, self.effective_room_cue)
            self.hour_of_day = REPRESENTATIVE_HOUR[self.cue_values["time_of_day"]]
            self.temp_c = REPRESENTATIVE_TEMP[self.cue_values["temperature"]]
            self.light_pct = REPRESENTATIVE_LIGHT[self.cue_values["light"]]
            self.device_states_cue = self.cue_values["device_states"]
            self.activity_cue = self.cue_values["activity"]
            self.last_command_cue = self.cue_values["last_command"]
        else:
            self._sync_freeplay_cues()

        self._refresh_ranking()

    def set_context(
        self,
        *,
        room: str | None = None,
        hour_of_day: float | None = None,
        temp_c: float | None = None,
        light_pct: float | None = None,
        device_states: str | None = None,
        activity: str | None = None,
        last_command: str | None = None,
        target_command: str | None = None,
        selected_device: str | None = None,
        accuracy: float | None = None,
        device_visuals_patch: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Update Free-play operator context sliders/room, discretize cues, and re-rank."""
        if self.mode == "scenario" and any(
            v is not None
            for v in (
                room,
                hour_of_day,
                temp_c,
                light_pct,
                device_states,
                activity,
                last_command,
                target_command,
                selected_device,
                device_visuals_patch,
            )
        ):
            raise DemoStateError(
                "Context sliders and target selection are fixed by the simulated household in Scenario mode. "
                "Switch to Free-play mode to set context manually."
            )

        if accuracy is not None:
            if not (0.25 <= accuracy <= 0.95):
                raise DemoStateError(f"Decoder accuracy slider must lie in [0.25, 0.95], got {accuracy}.")
            self.accuracy = float(accuracy)
            self.cm = uniform_accuracy_cm(self.accuracy)
            self.cm_counts = None
            self.cm_source = "uniform_slider"
            self.subject_id = None

        if self.mode == "free_play":
            if room is not None:
                res = resolve_room_cue(room, self.effective_room_cue)
                self.room_res = res
                self.effective_room_cue = res.effective_room_cue
            if hour_of_day is not None:
                discretize_hour(hour_of_day)
                self.hour_of_day = float(hour_of_day)
            if temp_c is not None:
                discretize_temperature(temp_c)
                self.temp_c = float(temp_c)
                self.device_visuals["temp_target_c"] = float(temp_c)
            if light_pct is not None:
                discretize_light(light_pct)
                self.light_pct = float(light_pct)
            if device_states is not None:
                if device_states not in CUE_DOMAINS["device_states"]:
                    raise DemoStateError(f"Invalid device_states '{device_states}'.")
                self.device_states_cue = device_states
            if last_command is not None:
                if last_command not in CUE_DOMAINS["last_command"]:
                    raise DemoStateError(f"Invalid last_command '{last_command}'.")
                self.last_command_cue = last_command
            if activity is not None:
                if activity not in CUE_DOMAINS["activity"]:
                    raise DemoStateError(f"Invalid activity '{activity}'.")
                self.activity_cue = activity
            elif room is not None or hour_of_day is not None or device_states is not None:
                self.activity_cue = infer_activity_from_context(
                    self.effective_room_cue,
                    discretize_hour(self.hour_of_day),
                    self.device_states_cue,
                )

            if selected_device is not None and target_command is None:
                if selected_device not in DEVICE_DEFAULT_TARGETS:
                    raise DemoStateError(f"Unknown device '{selected_device}'.")
                self.target_cmd_idx = self._resolve_command_index(DEVICE_DEFAULT_TARGETS[selected_device])
            elif target_command is not None:
                self.target_cmd_idx = self._resolve_command_index(target_command)

            if device_visuals_patch:
                for key, val in device_visuals_patch.items():
                    if key in ("lamp_level", "curtains_open"):
                        self.device_visuals[key] = max(0.0, min(1.0, float(val)))
                    elif key == "temp_target_c":
                        self.device_visuals[key] = float(val)
                    elif key in ("fan_on", "ac_on", "tv_on", "door_locked"):
                        self.device_visuals[key] = bool(val)

            self._sync_freeplay_cues()
            self._refresh_ranking()

        return self.get_state()

    def rank_preview(self, cue_overrides: dict[str, str] | None = None) -> dict[str, Any]:
        """Compute ranked menu without mutating active episode progress or weights."""
        if not cue_overrides:
            cue_obs = self.cue_obs
            cue_vals = self.cue_values
        else:
            cue_vals = {**self.cue_values, **cue_overrides}
            cue_obs = build_cue_obs_vector(cue_vals)
        hh_arg = self.hh if (self.mode == "scenario" and not cue_overrides) else None
        order = self.ranker.rank_commands(cue_obs, hh=hh_arg, trial_idx=self.episode_idx)
        scores = _cue_scores_for_display(self.ranker, cue_obs, hh=hh_arg, trial_idx=self.episode_idx)
        ranked_items = self._serialize_ranked_items(order, scores)
        return {
            "mode": self.mode,
            "strategy": self.strategy,
            "cue_values": cue_vals,
            "reliabilities": {
                cue: float(self.ranker.reliabilities[idx])
                for idx, cue in enumerate(CUE_NAMES)
            },
            "ranked_commands": ranked_items,
            "target_command": self.cmd_names[self.target_cmd_idx],
            "target_rank": int(np.flatnonzero(order == self.target_cmd_idx)[0]),
        }

    def press(self, action: str) -> dict[str, Any]:
        """Execute one MI press through the simulated confusion matrix and cursor/undo machine."""
        key = action.strip().lower()
        if key not in ACTION_ALIAS_TO_IDX:
            raise DemoStateError(
                f"Unknown MI action '{action}'. Expected one of {list(CLASS_NAMES)} or {list(NAVIGATION_MAP.values())}."
            )
        if self.episode_finished:
            raise DemoStateError("Current episode has already finished; call /api/next_episode or /api/reset.")

        intended_idx = ACTION_ALIAS_TO_IDX[key]
        u = float(self._episode_u[self.presses])
        decoded_idx = _decode_from_cdf(self.cm, intended_idx, u)
        self.presses += 1
        self.total_presses += 1

        intended_name = CLASS_NAMES[intended_idx]
        decoded_name = CLASS_NAMES[decoded_idx]
        correct = intended_idx == decoded_idx
        wrong_execution_now = False
        undo_event: str | None = None
        executed_cmd_name: str | None = None

        if self.pending_undo:
            if decoded_idx == 2:
                self.pending_undo = False
                self.undone_executions += 1
                self.total_undone_executions += 1
                undo_event = "undone"
                reverted_cmd = self.pending_wrong_cmd or "unknown"
                self.pending_wrong_cmd = None
                if self._saved_visuals_before_wrong is not None:
                    self.device_visuals = self._saved_visuals_before_wrong
                    self._saved_visuals_before_wrong = None
                self.undo_history.append(
                    {
                        "episode_idx": self.episode_idx,
                        "press_number": self.presses,
                        "event": "undone",
                        "command": reverted_cmd,
                    }
                )
            elif decoded_idx == 3:
                self.wrong_executions += 1
                self.total_wrong_executions += 1
                wrong_execution_now = True
                undo_event = "wrong_while_pending_undo"
                self.undo_history.append(
                    {
                        "episode_idx": self.episode_idx,
                        "press_number": self.presses,
                        "event": "wrong_while_pending_undo",
                        "command": self.pending_wrong_cmd or "unknown",
                    }
                )
        else:
            if decoded_idx == 0:
                if self.pos > 0:
                    self.pos -= 1
            elif decoded_idx == 1:
                if self.pos < self.frozen.menu_size - 1:
                    self.pos += 1
            elif decoded_idx == 3:
                sel_cmd_idx = int(self.current_ranking[self.pos])
                executed_cmd_name = self.cmd_names[sel_cmd_idx]
                if self.pos == self.target_rank:
                    self.completed = True
                    self.episode_finished = True
                    self.total_completed_episodes += 1
                    nxt_vis, dev_cue, last_cue = apply_command_to_virtual_devices(
                        self.device_visuals,
                        executed_cmd_name,
                    )
                    self.device_visuals = nxt_vis
                    if self.mode == "free_play":
                        self.device_states_cue = dev_cue
                        self.last_command_cue = last_cue
                else:
                    self.wrong_executions += 1
                    self.total_wrong_executions += 1
                    wrong_execution_now = True
                    self.pending_undo = True
                    self.pending_wrong_cmd = executed_cmd_name
                    self._saved_visuals_before_wrong = dict(self.device_visuals)
                    nxt_vis, _, _ = apply_command_to_virtual_devices(
                        self.device_visuals,
                        executed_cmd_name,
                    )
                    self.device_visuals = nxt_vis
                    undo_event = "wrong_executed"
                    self.undo_history.append(
                        {
                            "episode_idx": self.episode_idx,
                            "press_number": self.presses,
                            "event": "wrong_executed",
                            "command": executed_cmd_name,
                        }
                    )

        if not self.completed and self.presses >= self.budget:
            self.episode_finished = True

        if self.episode_finished:
            self.ranker.update(
                self.cue_obs,
                confirmed_cmd_idx=self.target_cmd_idx,
                completed=self.completed,
            )
            self.episode_history.append(
                {
                    "episode_idx": self.episode_idx,
                    "strategy": self.strategy,
                    "target_command": self.cmd_names[self.target_cmd_idx],
                    "target_rank": self.target_rank,
                    "presses": self.presses,
                    "completed": self.completed,
                    "wrong_executions": self.wrong_executions,
                    "undone_executions": self.undone_executions,
                    "unrecovered_wrong": self.wrong_executions - self.undone_executions,
                }
            )
            if self.pending_wrong_cmd is not None and not self.completed:
                self.undo_history.append(
                    {
                        "episode_idx": self.episode_idx,
                        "press_number": self.presses,
                        "event": "unrecovered_timeout",
                        "command": self.pending_wrong_cmd,
                    }
                )

        ts_iso = datetime.now(timezone.utc).isoformat()
        log_entry = {
            "timestamp": ts_iso,
            "seed": self.seed,
            "mode": self.mode,
            "strategy": self.strategy,
            "episode_idx": self.episode_idx,
            "context": dict(self.cue_values),
            "target_command": self.cmd_names[self.target_cmd_idx],
            "intended_command": f"{intended_name} ({NAVIGATION_MAP[intended_name]})",
            "decoded_command": f"{decoded_name} ({NAVIGATION_MAP[decoded_name]})",
            "intended_class": intended_name,
            "decoded_class": decoded_name,
            "executed_command": executed_cmd_name,
            "correct": bool(correct),
            "press_number": self.presses,
            "wrong_execution": bool(wrong_execution_now),
            "completed_episode": bool(self.completed),
        }
        self.session_log.append(log_entry)
        self.last_press_event = {
            "intended_class": intended_name,
            "intended_nav": NAVIGATION_MAP[intended_name],
            "decoded_class": decoded_name,
            "decoded_nav": NAVIGATION_MAP[decoded_name],
            "correct": bool(correct),
            "wrong_execution": bool(wrong_execution_now),
            "undo_event": undo_event,
            "executed_command": executed_cmd_name,
            "target_command": self.cmd_names[self.target_cmd_idx],
            "episode_finished": self.episode_finished,
            "completed": self.completed,
        }
        return self.get_state()

    def next_episode(self, target_command: str | None = None) -> dict[str, Any]:
        """Advance to the next episode while preserving learned cue reliabilities."""
        if not self.episode_finished and self.mode == "scenario":
            raise DemoStateError(
                "Current scenario episode is not finished yet; finish or reset first."
            )
        self.episode_idx += 1
        if self.mode == "free_play" and target_command is not None:
            self.target_cmd_idx = self._resolve_command_index(target_command)
        self._begin_episode()
        return self.get_state()

    def run_comparison(
        self,
        *,
        scenario: str | None = None,
        household_id: int | None = None,
        household_seed: int | None = None,
        seed: int | None = None,
        n_episodes: int | None = None,
    ) -> dict[str, Any]:
        """Run all 5 strategies on the same simulated household using evaluate_subject_on_household."""
        scen = scenario if scenario is not None else self.scenario
        if scen not in VALID_SCENARIOS:
            raise DemoStateError(f"Unknown scenario '{scen}'. Expected one of {VALID_SCENARIOS}.")
        hh_id = self.household_id if household_id is None else int(household_id)
        hh_seed = self.household_seed if household_seed is None else int(household_seed)
        eval_seed = self.seed if seed is None else int(seed)
        n_ep = self.frozen.n_episodes if n_episodes is None else int(n_episodes)

        hh = simulate_household(
            household_id=hh_id,
            scenario=scen,
            n_episodes=n_ep,
            menu_size=self.frozen.menu_size,
            n_noisy_cues=4,
            seed=hh_seed,
        )
        raw_res = evaluate_subject_on_household(
            hh=hh,
            cm_counts=None,
            fixed_cm=self.cm,
            alpha=self.frozen.selected_alpha,
            prior_reliabilities=self.prior_reliabilities,
            engine_cfg=self.engine_cfg,
            budget=self.budget,
            n_bootstrap_cm=1,
            seed=eval_seed,
            strategies=STRATEGIES,
        )

        rows = []
        for st in STRATEGIES:
            r = raw_res[st]
            rows.append(
                {
                    "strategy": st,
                    "mean_presses_capped": float(r["mean_presses_capped"]),
                    "mean_presses_completed": float(r["mean_presses_completed"]),
                    "completion_rate": float(r["completion_rate"]),
                    "mean_wrong_executions": float(r["mean_wrong_executions"]),
                    "mean_target_rank": float(r["mean_target_rank"]),
                }
            )
        payload = {
            "label": COMPARISON_LABEL,
            "scenario": scen,
            "household_id": hh_id,
            "household_seed": hh_seed,
            "seed": eval_seed,
            "n_episodes": n_ep,
            "budget": self.budget,
            "menu_size": self.frozen.menu_size,
            "cm_source": self.cm_source,
            "decoder_accuracy": self.accuracy,
            "learning_rate": self.frozen.selected_learning_rate,
            "alpha": self.frozen.selected_alpha,
            "strategies": rows,
        }
        self.last_comparison = payload
        return payload

    def export_log_csv(self) -> str:
        """Serialize session log to CSV with explicit non-paper header, seed, and mode."""
        buf = io.StringIO()
        buf.write(f"# {CSV_SESSION_LABEL} | {BANNER_TEXT}\r\n")
        fieldnames = [
            "timestamp",
            "seed",
            "mode",
            "strategy",
            "episode_idx",
            "context",
            "target_command",
            "intended_command",
            "decoded_command",
            "executed_command",
            "correct",
            "press_number",
            "wrong_execution",
            "completed_episode",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in self.session_log:
            ctx_str = ";".join(f"{k}={v}" for k, v in row["context"].items())
            writer.writerow(
                {
                    "timestamp": row["timestamp"],
                    "seed": row["seed"],
                    "mode": row["mode"],
                    "strategy": row["strategy"],
                    "episode_idx": row["episode_idx"],
                    "context": ctx_str,
                    "target_command": row["target_command"],
                    "intended_command": row["intended_command"],
                    "decoded_command": row["decoded_command"],
                    "executed_command": row.get("executed_command") or "",
                    "correct": row["correct"],
                    "press_number": row["press_number"],
                    "wrong_execution": row["wrong_execution"],
                    "completed_episode": row["completed_episode"],
                }
            )
        return buf.getvalue()

    def _serialize_ranked_items(
        self,
        order: np.ndarray,
        scores: np.ndarray,
    ) -> list[dict[str, Any]]:
        items = []
        for rank_idx, cmd_idx_np in enumerate(order):
            cmd_idx = int(cmd_idx_np)
            spec = self.commands[cmd_idx]
            items.append(
                {
                    "rank": rank_idx,
                    "display_rank": rank_idx + 1,
                    "cmd_idx": cmd_idx,
                    "name": spec.name,
                    "is_macro": bool(spec.is_macro),
                    "reversible_low_risk": bool(spec.reversible_low_risk),
                    "score": float(scores[cmd_idx]),
                    "is_target": cmd_idx == self.target_cmd_idx,
                    "is_cursor": rank_idx == self.pos,
                }
            )
        return items

    def get_state(self) -> dict[str, Any]:
        """Return complete JSON-serializable state snapshot for UI and parity checks."""
        return {
            "working_title": WORKING_TITLE,
            "banner": BANNER_TEXT,
            "comparison_label": COMPARISON_LABEL,
            "csv_session_label": CSV_SESSION_LABEL,
            "mode": self.mode,
            "mode_label": MODE_LABELS[self.mode],
            "strategy": self.strategy,
            "scenario": self.scenario,
            "household_id": self.household_id,
            "household_seed": self.household_seed,
            "seed": self.seed,
            "episode_idx": self.episode_idx,
            "n_episodes": self.n_episodes,
            "frozen_config": {
                "selected_alpha": self.frozen.selected_alpha,
                "selected_learning_rate": self.frozen.selected_learning_rate,
                "budget": self.frozen.budget,
                "menu_size": self.frozen.menu_size,
                "n_episodes": self.frozen.n_episodes,
                "population_prior_reliabilities": list(self.frozen.population_prior_reliabilities),
            },
            "decoder": {
                "cm_source": self.cm_source,
                "accuracy": self.accuracy,
                "subject_id": self.subject_id,
                "confusion_matrix": self.cm.tolist(),
            },
            "room_info": {
                "physical_room": self.room_res.physical_room,
                "label": self.room_res.label,
                "effective_room_cue": self.room_res.effective_room_cue,
                "kept_previous_room_cue": self.room_res.kept_previous_room_cue,
                "has_devices": self.room_res.has_devices,
                "devices": list(self.room_res.devices),
                "notice": self.room_res.notice,
            },
            "sliders": {
                "hour_of_day": self.hour_of_day,
                "temp_c": self.temp_c,
                "light_pct": self.light_pct,
            },
            "discretization_spec": DISCRETIZATION_SPEC,
            "cue_values": dict(self.cue_values),
            "reliabilities": {
                cue: float(self.ranker.reliabilities[idx])
                for idx, cue in enumerate(CUE_NAMES)
            },
            "target_command": self.cmd_names[self.target_cmd_idx],
            "target_cmd_idx": self.target_cmd_idx,
            "target_rank": self.target_rank,
            "ranked_commands": self._serialize_ranked_items(self.current_ranking, self.current_scores),
            "navigation": {
                "pos": self.pos,
                "pending_undo": self.pending_undo,
                "pending_wrong_cmd": self.pending_wrong_cmd,
                "presses": self.presses,
                "budget": self.budget,
                "wrong_executions": self.wrong_executions,
                "undone_executions": self.undone_executions,
                "completed": self.completed,
                "episode_finished": self.episode_finished,
            },
            "totals": {
                "presses": self.total_presses,
                "wrong_executions": self.total_wrong_executions,
                "undone_executions": self.total_undone_executions,
                "completed_episodes": self.total_completed_episodes,
                "episodes_finished": len(self.episode_history),
            },
            "device_visuals": dict(self.device_visuals),
            "undo_history": list(self.undo_history[-25:]),
            "recent_log": list(self.session_log[-10:]),
            "last_press_event": self.last_press_event,
            "last_comparison": self.last_comparison,
            "rooms_catalog": {
                k: {
                    "label": v["label"],
                    "cue_room": v["cue_room"],
                    "has_devices": v["has_devices"],
                    "devices": list(v["devices"]),
                    "notice": v["notice"],
                }
                for k, v in ROOM_METADATA.items()
            },
        }
