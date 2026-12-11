"""Simulated smart-home household context generative model (Step E).

All household episodes, cues, and command intents generated here are explicitly
synthetic ("simulated") and documented so the study separates empirical PhysioNet
MI EEG errors from simulated environmental context distributions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CUE_NAMES: tuple[str, ...] = (
    "room",
    "time_of_day",
    "device_states",
    "activity",
    "light",
    "temperature",
    "last_command",
)

CUE_DOMAINS: dict[str, tuple[str, ...]] = {
    "room": ("bedroom", "living_room", "kitchen", "entryway"),
    "time_of_day": ("morning", "afternoon", "evening", "night"),
    "device_states": ("all_off", "lights_active", "media_active", "climate_high"),
    "activity": ("waking_up", "relaxing", "cooking_active", "leaving_resting"),
    "light": ("dark", "dim", "bright"),
    "temperature": ("cool", "comfortable", "warm"),
    "last_command": ("none", "lighting", "climate", "media", "security_mode"),
}


@dataclass(frozen=True)
class CommandSpec:
    """Metadata and reversibility tag for one display command or macro."""

    name: str
    is_macro: bool
    reversible_low_risk: bool


# Ordered catalog up to M=16 commands; default M=12 is the first 12 sorted neutrally
ALL_COMMANDS_16: tuple[CommandSpec, ...] = (
    CommandSpec("Comfort", is_macro=True, reversible_low_risk=True),
    CommandSpec("Sleep", is_macro=True, reversible_low_risk=True),
    CommandSpec("Away", is_macro=True, reversible_low_risk=False),
    CommandSpec("Lights On", is_macro=False, reversible_low_risk=True),
    CommandSpec("Lights Off", is_macro=False, reversible_low_risk=True),
    CommandSpec("Dim Lights", is_macro=False, reversible_low_risk=True),
    CommandSpec("AC/Fan On", is_macro=False, reversible_low_risk=True),
    CommandSpec("AC/Fan Off", is_macro=False, reversible_low_risk=True),
    CommandSpec("Temp Up", is_macro=False, reversible_low_risk=True),
    CommandSpec("Temp Down", is_macro=False, reversible_low_risk=True),
    CommandSpec("Media Toggle", is_macro=False, reversible_low_risk=True),
    CommandSpec("Lock Doors", is_macro=False, reversible_low_risk=False),
    CommandSpec("Curtains Open", is_macro=False, reversible_low_risk=True),
    CommandSpec("Curtains Close", is_macro=False, reversible_low_risk=True),
    CommandSpec("TV Volume Up", is_macro=False, reversible_low_risk=True),
    CommandSpec("Kettle On", is_macro=False, reversible_low_risk=False),
)

COMMANDS_8_NAMES: tuple[str, ...] = (
    "AC/Fan On",
    "Away",
    "Comfort",
    "Dim Lights",
    "Lights Off",
    "Lights On",
    "Lock Doors",
    "Sleep",
)

# Compatibility specification: cmd_name -> cue_name -> dict[cue_value, logit_boost]
# Unspecified cue values receive baseline logit 0.0. Softmax(beta=1.0) defines P_info(x_c | y).
_SEMANTIC_PROFILE: dict[str, dict[str, dict[str, float]]] = {
    "Comfort": {
        "room": {"living_room": 2.4, "bedroom": 0.9},
        "time_of_day": {"evening": 2.1, "afternoon": 1.0},
        "device_states": {"all_off": 1.6, "lights_active": 1.2},
        "activity": {"relaxing": 2.5},
        "light": {"dim": 1.7, "dark": 1.1},
        "temperature": {"warm": 1.8, "cool": 1.3},
        "last_command": {"none": 1.6, "security_mode": 1.0},
    },
    "Sleep": {
        "room": {"bedroom": 2.8},
        "time_of_day": {"night": 2.8, "evening": 0.7},
        "device_states": {"lights_active": 1.8, "media_active": 1.0},
        "activity": {"leaving_resting": 2.6, "relaxing": 0.9},
        "light": {"bright": 1.6, "dim": 1.6},
        "temperature": {"warm": 1.5, "comfortable": 0.9},
        "last_command": {"lighting": 1.4, "media": 1.4},
    },
    "Away": {
        "room": {"entryway": 2.9},
        "time_of_day": {"morning": 2.3, "afternoon": 1.1},
        "device_states": {"lights_active": 1.7, "climate_high": 1.3},
        "activity": {"leaving_resting": 2.7},
        "light": {"bright": 1.9, "dim": 0.8},
        "temperature": {"comfortable": 1.4, "warm": 1.0},
        "last_command": {"lighting": 1.3, "none": 1.3},
    },
    "Lights On": {
        "room": {"kitchen": 1.7, "living_room": 1.4, "entryway": 1.3},
        "time_of_day": {"evening": 2.1, "morning": 1.4},
        "device_states": {"all_off": 2.6},
        "activity": {"waking_up": 1.9, "cooking_active": 1.8},
        "light": {"dark": 2.9},
        "temperature": {"comfortable": 1.3, "cool": 0.9},
        "last_command": {"none": 1.9, "security_mode": 1.2},
    },
    "Lights Off": {
        "room": {"bedroom": 1.8, "kitchen": 1.5, "living_room": 1.1},
        "time_of_day": {"night": 1.9, "morning": 1.3},
        "device_states": {"lights_active": 2.7},
        "activity": {"leaving_resting": 2.1, "waking_up": 0.9},
        "light": {"bright": 2.7},
        "temperature": {"comfortable": 1.2},
        "last_command": {"lighting": 2.0, "media": 1.0},
    },
    "Dim Lights": {
        "room": {"living_room": 2.3, "bedroom": 1.6},
        "time_of_day": {"evening": 2.4, "night": 1.3},
        "device_states": {"lights_active": 2.1, "media_active": 1.8},
        "activity": {"relaxing": 2.5},
        "light": {"bright": 2.7},
        "temperature": {"comfortable": 1.3},
        "last_command": {"media": 2.2, "lighting": 1.2},
    },
    "AC/Fan On": {
        "room": {"living_room": 1.8, "kitchen": 1.6, "bedroom": 1.4},
        "time_of_day": {"afternoon": 2.5, "evening": 1.1},
        "device_states": {"all_off": 1.6, "lights_active": 1.2},
        "activity": {"cooking_active": 2.1, "relaxing": 1.3},
        "light": {"bright": 1.6},
        "temperature": {"warm": 3.0},
        "last_command": {"none": 1.5, "climate": 1.3},
    },
    "AC/Fan Off": {
        "room": {"bedroom": 1.9, "living_room": 1.5},
        "time_of_day": {"night": 2.0, "morning": 1.7},
        "device_states": {"climate_high": 2.9},
        "activity": {"waking_up": 1.9, "leaving_resting": 1.6},
        "light": {"dark": 1.4, "dim": 1.3},
        "temperature": {"cool": 2.9},
        "last_command": {"climate": 2.3},
    },
    "Temp Up": {
        "room": {"bedroom": 2.0, "living_room": 1.7},
        "time_of_day": {"morning": 2.2, "night": 1.5},
        "device_states": {"climate_high": 1.7, "all_off": 1.2},
        "activity": {"waking_up": 2.2, "relaxing": 1.2},
        "light": {"dim": 1.4, "dark": 1.2},
        "temperature": {"cool": 3.0},
        "last_command": {"climate": 2.4},
    },
    "Temp Down": {
        "room": {"kitchen": 1.9, "living_room": 1.8, "bedroom": 1.4},
        "time_of_day": {"afternoon": 2.4, "evening": 1.2},
        "device_states": {"climate_high": 2.1, "lights_active": 1.0},
        "activity": {"cooking_active": 2.0, "relaxing": 1.4},
        "light": {"bright": 1.5},
        "temperature": {"warm": 2.9},
        "last_command": {"climate": 2.3, "lighting": 0.9},
    },
    "Media Toggle": {
        "room": {"living_room": 2.9},
        "time_of_day": {"evening": 2.4, "afternoon": 1.2},
        "device_states": {"media_active": 2.5, "lights_active": 1.1},
        "activity": {"relaxing": 2.8},
        "light": {"dim": 2.1},
        "temperature": {"comfortable": 1.8},
        "last_command": {"media": 2.3, "lighting": 1.1},
    },
    "Lock Doors": {
        "room": {"entryway": 2.5, "bedroom": 1.1},
        "time_of_day": {"night": 2.2, "morning": 1.3},
        "device_states": {"all_off": 2.0, "lights_active": 0.9},
        "activity": {"leaving_resting": 2.5},
        "light": {"dark": 1.8, "dim": 1.1},
        "temperature": {"comfortable": 1.4},
        "last_command": {"security_mode": 2.4, "none": 1.2},
    },
    "Curtains Open": {
        "room": {"living_room": 1.8, "bedroom": 1.7},
        "time_of_day": {"morning": 2.9},
        "device_states": {"lights_active": 1.5, "all_off": 1.3},
        "activity": {"waking_up": 2.8},
        "light": {"dark": 1.7, "dim": 1.2},
        "temperature": {"cool": 1.5},
        "last_command": {"none": 1.8, "lighting": 1.2},
    },
    "Curtains Close": {
        "room": {"bedroom": 1.9, "living_room": 1.7},
        "time_of_day": {"evening": 2.2, "night": 1.7},
        "device_states": {"lights_active": 1.6, "media_active": 1.4},
        "activity": {"relaxing": 1.9, "leaving_resting": 1.5},
        "light": {"bright": 2.2},
        "temperature": {"warm": 1.4},
        "last_command": {"lighting": 1.5, "media": 1.4},
    },
    "TV Volume Up": {
        "room": {"living_room": 2.9},
        "time_of_day": {"evening": 2.2, "afternoon": 1.3},
        "device_states": {"media_active": 3.0},
        "activity": {"relaxing": 2.6},
        "light": {"dim": 1.9},
        "temperature": {"comfortable": 1.6},
        "last_command": {"media": 2.8},
    },
    "Kettle On": {
        "room": {"kitchen": 3.1},
        "time_of_day": {"morning": 2.5, "afternoon": 1.4},
        "device_states": {"lights_active": 1.5, "all_off": 1.1},
        "activity": {"cooking_active": 2.8, "waking_up": 1.4},
        "light": {"bright": 1.8},
        "temperature": {"cool": 1.4, "comfortable": 1.0},
        "last_command": {"none": 1.6, "lighting": 1.3},
    },
}


def get_commands(menu_size: int = 12) -> list[CommandSpec]:
    """Return menu items in deterministic neutral alphabetical fixed-menu order."""
    if menu_size == 8:
        subset = [c for c in ALL_COMMANDS_16 if c.name in COMMANDS_8_NAMES]
    elif menu_size in (12, 16):
        subset = list(ALL_COMMANDS_16[:menu_size])
    else:
        raise ValueError(f"Unsupported menu_size={menu_size}; expected 8, 12, or 16.")
    return sorted(subset, key=lambda c: c.name)


def build_cue_likelihood_tables(
    commands: list[CommandSpec],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build P_info(x_c | y) and anti-predictive P_anti(x_c | y) tables per cue.

    Returns:
        info_tables: dict mapping cue -> array shape (M, V_c) with rows summing to 1.
        anti_tables: dict mapping cue -> array shape (M, V_c) favoring conflicting commands.
    """
    info_tables: dict[str, np.ndarray] = {}
    anti_tables: dict[str, np.ndarray] = {}
    for cue in CUE_NAMES:
        vals = CUE_DOMAINS[cue]
        mat = np.zeros((len(commands), len(vals)), dtype=np.float64)
        for m_idx, cmd in enumerate(commands):
            spec = _SEMANTIC_PROFILE[cmd.name][cue]
            logits = np.array([spec.get(v, 0.0) for v in vals], dtype=np.float64)
            logits -= np.max(logits)
            probs = np.exp(logits)
            mat[m_idx] = probs / np.sum(probs)
        info_tables[cue] = mat

        # Anti-predictive likelihood matches the average profile of all *other* commands,
        # downweighting the true command's preferred cue values for misleading-cue stress tests.
        anti = np.zeros_like(mat)
        for m_idx in range(len(commands)):
            others = np.delete(mat, m_idx, axis=0).mean(axis=0)
            inv = (1.0 - mat[m_idx]) * 0.75 + others * 0.25
            anti[m_idx] = inv / np.sum(inv)
        anti_tables[cue] = anti
    return info_tables, anti_tables


@dataclass
class HouseholdScenarioConfig:
    """Simulated household specification and per-trial generative trajectory."""

    household_id: int
    scenario: str
    commands: list[CommandSpec]
    cmd_prior: np.ndarray  # shape (M,)
    noise_dists: dict[str, np.ndarray]  # cue -> shape (V_c,)
    reliability_schedule: np.ndarray  # shape (n_episodes, n_cues) in [-1, 1]
    true_intents: np.ndarray  # shape (n_episodes,) int
    cue_observations: np.ndarray  # shape (n_episodes, n_cues) int (value index in CUE_DOMAINS[cue])


def _sample_reliability_schedule(
    scenario: str,
    n_episodes: int,
    rng: np.random.Generator,
    n_noisy_cues: int = 4,
) -> np.ndarray:
    """Construct (n_episodes, 7) true reliability schedule for the requested scenario."""
    n_cues = len(CUE_NAMES)
    sched = np.zeros((n_episodes, n_cues), dtype=np.float64)
    dev_idx = CUE_NAMES.index("device_states")
    other_idx = [i for i in range(n_cues) if i != dev_idx]

    if scenario == "stationary_heterogeneous":
        perm = rng.permutation(other_idx)
        n_weak = int(np.clip(n_noisy_cues, 0, len(other_idx)))
        weak_set = set(perm[:n_weak].tolist())
        r = np.zeros(n_cues, dtype=np.float64)
        r[dev_idx] = rng.uniform(0.50, 0.75)
        for i in other_idx:
            r[i] = rng.uniform(0.02, 0.14) if i in weak_set else rng.uniform(0.70, 0.92)
        sched[:] = r[None, :]

    elif scenario == "abrupt_drift":
        perm = rng.permutation(other_idx)
        r_a = np.zeros(n_cues, dtype=np.float64)
        r_b = np.zeros(n_cues, dtype=np.float64)
        r_a[dev_idx] = rng.uniform(0.45, 0.65)
        r_b[dev_idx] = rng.uniform(0.25, 0.45)
        for idx_pos, cue_i in enumerate(perm):
            if idx_pos < 3:
                r_a[cue_i] = rng.uniform(0.75, 0.92)
                r_b[cue_i] = rng.uniform(-0.65, -0.35)
            else:
                r_a[cue_i] = rng.uniform(0.02, 0.15)
                r_b[cue_i] = rng.uniform(0.75, 0.92)
        half = n_episodes // 2
        sched[:half] = r_a[None, :]
        sched[half:] = r_b[None, :]

    elif scenario == "gradual_drift":
        perm = rng.permutation(other_idx)
        r_a = np.zeros(n_cues, dtype=np.float64)
        r_b = np.zeros(n_cues, dtype=np.float64)
        r_a[dev_idx] = 0.55
        r_b[dev_idx] = 0.40
        for idx_pos, cue_i in enumerate(perm):
            if idx_pos < 3:
                r_a[cue_i] = rng.uniform(0.75, 0.90)
                r_b[cue_i] = rng.uniform(0.05, 0.15)
            else:
                r_a[cue_i] = rng.uniform(0.05, 0.15)
                r_b[cue_i] = rng.uniform(0.75, 0.90)
        alphas = np.linspace(0.0, 1.0, n_episodes)[:, None]
        sched = (1.0 - alphas) * r_a[None, :] + alphas * r_b[None, :]

    elif scenario == "misleading_cues":
        # Non-device cues are split between strong trustworthy sensors and actively misleading sensors
        perm = rng.permutation(other_idx)
        r = np.zeros(n_cues, dtype=np.float64)
        r[dev_idx] = rng.uniform(0.45, 0.65)
        for idx_pos, cue_i in enumerate(perm):
            if idx_pos < 3:
                r[cue_i] = rng.uniform(-0.90, -0.60)
            elif idx_pos < 5:
                r[cue_i] = rng.uniform(0.75, 0.92)
            else:
                r[cue_i] = rng.uniform(0.02, 0.12)
        sched[:] = r[None, :]

    elif scenario == "uniform_cues":
        # Boundary case where equal cue weights already match the generative structure
        r = np.full(n_cues, 0.60, dtype=np.float64)
        sched[:] = r[None, :]

    elif scenario == "very_noisy_home":
        # Boundary case where nearly all environmental cues are unreliable noise
        r = rng.uniform(0.02, 0.12, size=n_cues)
        sched[:] = r[None, :]

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    return sched


def simulate_household(
    household_id: int,
    scenario: str = "stationary_heterogeneous",
    n_episodes: int = 120,
    menu_size: int = 12,
    n_noisy_cues: int = 4,
    seed: int = 42,
) -> HouseholdScenarioConfig:
    """Generate a complete simulated smart-home interaction sequence."""
    rng = np.random.default_rng(seed)
    commands = get_commands(menu_size=menu_size)
    info_tables, anti_tables = build_cue_likelihood_tables(commands)
    m_cnt = len(commands)

    # Mildly realistic household usage skew (Dirichlet concentration 2.5)
    cmd_prior = rng.dirichlet(np.full(m_cnt, 2.5))
    noise_dists = {
        cue: rng.dirichlet(np.full(len(CUE_DOMAINS[cue]), 3.0))
        for cue in CUE_NAMES
    }
    rel_sched = _sample_reliability_schedule(
        scenario=scenario,
        n_episodes=n_episodes,
        rng=rng,
        n_noisy_cues=n_noisy_cues,
    )

    intents = rng.choice(m_cnt, size=n_episodes, p=cmd_prior)
    obs = np.zeros((n_episodes, len(CUE_NAMES)), dtype=np.int64)

    for t in range(n_episodes):
        y = int(intents[t])
        for c_idx, cue in enumerate(CUE_NAMES):
            r = float(rel_sched[t, c_idx])
            if r >= 0.0:
                p_obs = r * info_tables[cue][y] + (1.0 - r) * noise_dists[cue]
            else:
                ar = abs(r)
                p_obs = ar * anti_tables[cue][y] + (1.0 - ar) * noise_dists[cue]
            p_obs = p_obs / np.sum(p_obs)
            obs[t, c_idx] = int(rng.choice(len(CUE_DOMAINS[cue]), p=p_obs))

    return HouseholdScenarioConfig(
        household_id=household_id,
        scenario=scenario,
        commands=commands,
        cmd_prior=cmd_prior,
        noise_dists=noise_dists,
        reliability_schedule=rel_sched,
        true_intents=intents,
        cue_observations=obs,
    )


def oracle_cue_log_likelihoods(
    hh: HouseholdScenarioConfig,
    trial_idx: int,
    info_tables: dict[str, np.ndarray],
    anti_tables: dict[str, np.ndarray],
) -> np.ndarray:
    """Exact generative log-likelihoods + prior for the Oracle upper bound."""
    scores = np.log(np.maximum(hh.cmd_prior, 1e-12)).copy()
    x = hh.cue_observations[trial_idx]
    rel = hh.reliability_schedule[trial_idx]
    for c_idx, cue in enumerate(CUE_NAMES):
        v = int(x[c_idx])
        r = float(rel[c_idx])
        p_noise = float(hh.noise_dists[cue][v])
        if r >= 0.0:
            p_vec = r * info_tables[cue][:, v] + (1.0 - r) * p_noise
        else:
            ar = abs(r)
            p_vec = ar * anti_tables[cue][:, v] + (1.0 - ar) * p_noise
        scores += np.log(np.maximum(p_vec, 1e-12))
    return scores
