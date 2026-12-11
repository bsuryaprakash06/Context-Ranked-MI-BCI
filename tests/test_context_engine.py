"""Unit tests for Step E household simulator, online context engine, and MI display evaluator."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bci_study.context_engine import (
    ContextEngineConfig,
    OnlineContextRanker,
    fit_dev_population_prior,
)
from bci_study.household_sim import (
    CUE_NAMES,
    get_commands,
    simulate_household,
)
from bci_study.mi_display_eval import (
    bootstrap_smoothed_cm,
    confusion_from_oof,
    evaluate_subject_on_household,
    navigate_menu_episode,
    uniform_accuracy_cm,
)


def test_household_scenarios_and_negative_misleading_cues():
    for scen in (
        "stationary_heterogeneous",
        "abrupt_drift",
        "gradual_drift",
        "misleading_cues",
        "uniform_cues",
        "very_noisy_home",
    ):
        hh = simulate_household(0, scenario=scen, n_episodes=60, menu_size=12, seed=101)
        assert hh.true_intents.shape == (60,)
        assert hh.cue_observations.shape == (60, len(CUE_NAMES))
        assert np.isclose(hh.cmd_prior.sum(), 1.0)
        if scen == "misleading_cues":
            assert np.any(hh.reliability_schedule < -0.5)
        if scen == "uniform_cues":
            assert np.allclose(hh.reliability_schedule, 0.60)
        if scen == "abrupt_drift":
            assert not np.allclose(hh.reliability_schedule[0], hh.reliability_schedule[-1])


def test_menu_navigation_perfect_and_error_undo():
    rng = np.random.default_rng(7)
    cm_perf = uniform_accuracy_cm(1.0)
    out = navigate_menu_episode(target_rank=5, menu_size=12, cm=cm_perf, rng=rng, budget=25)
    assert out["completed"] is True
    assert out["presses"] == 6
    assert out["wrong_executions"] == 0

    # Forced error: 'down' (row 1) always predicts 'select' (3), while 'cancel' (row 2) always works
    cm_err = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    out_err = navigate_menu_episode(target_rank=3, menu_size=12, cm=cm_err, rng=rng, budget=4)
    assert out_err["completed"] is False
    assert out_err["wrong_executions"] == 2
    assert out_err["undone_executions"] == 2
    assert out_err["unrecovered_wrong"] == 0


def test_learned_multi_cue_beats_equal_in_misleading_and_skips_uncompleted():
    prior = fit_dev_population_prior(n_households=16, n_episodes=80, seed=55)
    assert prior.shape == (len(CUE_NAMES),)
    assert np.all((prior >= 0.05) & (prior <= 0.95))

    hh = simulate_household(1, scenario="misleading_cues", n_episodes=150, menu_size=12, seed=99)
    cfg = ContextEngineConfig(learning_rate=0.25)

    # Verify update(completed=False) does not mutate weights
    ranker = OnlineContextRanker("learned_multi_cue", hh.commands, cfg=cfg, prior_reliabilities=prior)
    w0 = ranker.reliabilities.copy()
    ranker.update(hh.cue_observations[0], int(hh.true_intents[0]), completed=False)
    assert np.allclose(ranker.reliabilities, w0)

    cm = uniform_accuracy_cm(0.75)
    res = evaluate_subject_on_household(
        hh=hh,
        cm_counts=None,
        fixed_cm=cm,
        alpha=0.5,
        prior_reliabilities=prior,
        engine_cfg=cfg,
        budget=25,
        n_bootstrap_cm=1,
        seed=12,
    )
    assert res["learned_multi_cue"]["mean_presses_capped"] < res["fixed_equal_weights"]["mean_presses_capped"]
    assert res["learned_multi_cue"]["mean_target_rank"] < res["fixed_equal_weights"]["mean_target_rank"]
    assert res["oracle"]["mean_target_rank"] <= res["learned_multi_cue"]["mean_target_rank"]


def test_oof_cm_smoothing_and_bootstrap_validity():
    y_true = np.repeat(np.arange(4), 22)
    y_pred = y_true.copy()
    y_pred[:6] = 2
    stats = confusion_from_oof(subject_id=99, y_true=y_true, y_pred=y_pred, alpha=0.5)
    assert stats.counts.shape == (4, 4)
    assert np.allclose(stats.smoothed_cm.sum(axis=1), 1.0)
    assert np.all(stats.smoothed_cm > 0.0)

    rng = np.random.default_rng(123)
    boot_cm = bootstrap_smoothed_cm(stats.counts, alpha=0.5, rng=rng)
    assert np.allclose(boot_cm.sum(axis=1), 1.0)
    assert np.all(boot_cm > 0.0)
    assert len(get_commands(8)) == 8
    assert len(get_commands(16)) == 16
