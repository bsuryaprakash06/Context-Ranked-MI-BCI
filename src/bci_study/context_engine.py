"""Online context ranking & cue-reliability learning engine (Step E).

Implements the five pre-registered strategies evaluated in Step E:
1. fixed_menu: static command list order.
2. device_state_only: ranks using device_states likelihood alone.
3. fixed_equal_weights: sums equal log-likelihoods across all 7 cues.
4. learned_multi_cue: initializes cue reliabilities from a simulated Dev population
   prior (cold start) and adapts per-cue reliabilities online from completed choices.
5. oracle: exact Bayesian log-posterior using true household generative parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bci_study.household_sim import (
    CUE_NAMES,
    CommandSpec,
    HouseholdScenarioConfig,
    build_cue_likelihood_tables,
    oracle_cue_log_likelihoods,
    simulate_household,
)

STRATEGIES: tuple[str, ...] = (
    "fixed_menu",
    "device_state_only",
    "fixed_equal_weights",
    "learned_multi_cue",
    "oracle",
)

EPS = 1e-12


@dataclass
class ContextEngineConfig:
    """Frozen context-engine hyperparameters selected on Development data only."""

    learning_rate: float = 0.20
    min_reliability: float = 0.0
    max_reliability: float = 0.98
    grad_clip: float = 2.0
    use_population_prior: bool = True


def fit_dev_population_prior(
    n_households: int = 32,
    n_episodes: int = 120,
    menu_size: int = 12,
    n_noisy_cues: int = 4,
    seed: int = 1042,
) -> np.ndarray:
    """Estimate initial cue reliability prior vector from simulated Dev households only.

    Uses only simulated training households under the baseline heterogeneous generator,
    never touching Held-Out Test parameters or EEG test subjects.
    """
    rels = []
    for h_idx in range(n_households):
        hh = simulate_household(
            household_id=h_idx,
            scenario="stationary_heterogeneous",
            n_episodes=n_episodes,
            menu_size=menu_size,
            n_noisy_cues=n_noisy_cues,
            seed=seed + h_idx,
        )
        rels.append(hh.reliability_schedule.mean(axis=0))
    prior = np.mean(np.stack(rels, axis=0), axis=0)
    return np.clip(prior, 0.05, 0.95)


class OnlineContextRanker:
    """Context ranker maintaining online per-cue reliability estimates for one strategy."""

    def __init__(
        self,
        strategy: str,
        commands: list[CommandSpec],
        cfg: ContextEngineConfig | None = None,
        prior_reliabilities: np.ndarray | None = None,
        tables: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None = None,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")
        self.strategy = strategy
        self.commands = commands
        self.n_commands = len(commands)
        self.cfg = cfg if cfg is not None else ContextEngineConfig()
        if tables is None:
            self.info_tables, self.anti_tables = build_cue_likelihood_tables(commands)
        else:
            self.info_tables, self.anti_tables = tables
        # Marginal cue-value probabilities under uniform command prior P_bar(x_c)
        self.marginal_tables: dict[str, np.ndarray] = {
            cue: mat.mean(axis=0) for cue, mat in self.info_tables.items()
        }
        self._info_list = [self.info_tables[cue] for cue in CUE_NAMES]
        self._marg_list = [self.marginal_tables[cue] for cue in CUE_NAMES]
        self._log_info_list = [np.log(np.maximum(mat, EPS)) for mat in self._info_list]
        self.dev_cue_idx = CUE_NAMES.index("device_states")

        if prior_reliabilities is not None and self.cfg.use_population_prior:
            init_r = np.clip(
                np.asarray(prior_reliabilities, dtype=np.float64),
                self.cfg.min_reliability,
                self.cfg.max_reliability,
            )
        else:
            init_r = np.full(len(CUE_NAMES), 0.50, dtype=np.float64)
        self.reliabilities = init_r.copy()
        # Tiny fixed-menu tie-break so identical scores fall back to fixed display order
        self._tie_break = np.arange(self.n_commands, dtype=np.float64) * (-1e-9)

    def rank_commands(
        self,
        cue_obs: np.ndarray,
        hh: HouseholdScenarioConfig | None = None,
        trial_idx: int = 0,
    ) -> np.ndarray:
        """Return command indices sorted from top rank (index 0) to bottom rank (M-1)."""
        if self.strategy == "fixed_menu":
            return np.arange(self.n_commands, dtype=np.int64)

        if self.strategy == "device_state_only":
            v = int(cue_obs[self.dev_cue_idx])
            scores = self._log_info_list[self.dev_cue_idx][:, v]

        elif self.strategy == "fixed_equal_weights":
            scores = np.zeros(self.n_commands, dtype=np.float64)
            for c_idx in range(len(CUE_NAMES)):
                scores += self._log_info_list[c_idx][:, int(cue_obs[c_idx])]

        elif self.strategy == "learned_multi_cue":
            scores = np.zeros(self.n_commands, dtype=np.float64)
            rels = self.reliabilities
            for c_idx in range(len(CUE_NAMES)):
                v = int(cue_obs[c_idx])
                r = float(rels[c_idx])
                p_mix = r * self._info_list[c_idx][:, v] + (1.0 - r) * self._marg_list[c_idx][v]
                scores += np.log(np.maximum(p_mix, EPS))

        elif self.strategy == "oracle":
            if hh is None:
                raise ValueError("Oracle strategy requires HouseholdScenarioConfig and trial_idx.")
            scores = oracle_cue_log_likelihoods(hh, trial_idx, self.info_tables, self.anti_tables)

        else:
            raise ValueError(f"Unhandled strategy: {self.strategy}")

        return np.argsort(-(scores + self._tie_break), kind="mergesort")

    def target_rank(
        self,
        cue_obs: np.ndarray,
        true_cmd_idx: int,
        hh: HouseholdScenarioConfig | None = None,
        trial_idx: int = 0,
    ) -> int:
        """Fast 0-indexed rank of true_cmd_idx without full argsort overhead."""
        if self.strategy == "fixed_menu":
            return int(true_cmd_idx)

        if self.strategy == "learned_multi_cue":
            rels = self.reliabilities
            p_mix = np.empty((7, self.n_commands), dtype=np.float64)
            p_mix[0] = rels[0] * self._info_list[0][:, int(cue_obs[0])] + (1.0 - rels[0]) * self._marg_list[0][int(cue_obs[0])]
            p_mix[1] = rels[1] * self._info_list[1][:, int(cue_obs[1])] + (1.0 - rels[1]) * self._marg_list[1][int(cue_obs[1])]
            p_mix[2] = rels[2] * self._info_list[2][:, int(cue_obs[2])] + (1.0 - rels[2]) * self._marg_list[2][int(cue_obs[2])]
            p_mix[3] = rels[3] * self._info_list[3][:, int(cue_obs[3])] + (1.0 - rels[3]) * self._marg_list[3][int(cue_obs[3])]
            p_mix[4] = rels[4] * self._info_list[4][:, int(cue_obs[4])] + (1.0 - rels[4]) * self._marg_list[4][int(cue_obs[4])]
            p_mix[5] = rels[5] * self._info_list[5][:, int(cue_obs[5])] + (1.0 - rels[5]) * self._marg_list[5][int(cue_obs[5])]
            p_mix[6] = rels[6] * self._info_list[6][:, int(cue_obs[6])] + (1.0 - rels[6]) * self._marg_list[6][int(cue_obs[6])]
            scores = np.log(np.maximum(p_mix, EPS)).sum(axis=0) + self._tie_break
            t_score = scores[true_cmd_idx]
            return int(np.count_nonzero(scores > t_score))

        ranking = self.rank_commands(cue_obs, hh=hh, trial_idx=trial_idx)
        return int(np.flatnonzero(ranking == true_cmd_idx)[0])

    def update(self, cue_obs: np.ndarray, confirmed_cmd_idx: int, completed: bool) -> None:
        """Update online cue reliabilities only when confirmed execution completes an episode."""
        if self.strategy != "learned_multi_cue" or not completed:
            return

        y = int(confirmed_cmd_idx)
        rels = self.reliabilities
        lr = self.cfg.learning_rate
        g_clip = self.cfg.grad_clip
        r_min = self.cfg.min_reliability
        r_max = self.cfg.max_reliability
        for c_idx in range(len(CUE_NAMES)):
            v = int(cue_obs[c_idx])
            p_info = float(self._info_list[c_idx][y, v])
            p_marg = float(self._marg_list[c_idx][v])
            r = float(rels[c_idx])
            denom = r * p_info + (1.0 - r) * p_marg
            if denom < EPS:
                denom = EPS
            grad = (p_info - p_marg) / denom
            if grad > g_clip:
                grad = g_clip
            elif grad < -g_clip:
                grad = -g_clip
            nr = r + lr * grad
            if nr < r_min:
                nr = r_min
            elif nr > r_max:
                nr = r_max
            rels[c_idx] = nr
