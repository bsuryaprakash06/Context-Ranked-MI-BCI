"""Parity tests verifying demo backend matches batch bci_study exactly for 3 fixed seeds."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from bci_study.context_engine import STRATEGIES
from bci_study.household_sim import simulate_household
from bci_study.mi_display_eval import (
    evaluate_subject_on_household,
    navigate_menu_episode,
    uniform_accuracy_cm,
)
from demo.backend.app import create_app
from demo.backend.config import load_frozen_config
from demo.backend.session import DemoSession

PARITY_SEEDS = (42, 123, 999)


def _policy_action_from_state(nav: dict, target_rank: int) -> str:
    if nav["pending_undo"]:
        return "both_fists"
    pos = int(nav["pos"])
    if pos < target_rank:
        return "right_fist"
    if pos > target_rank:
        return "left_fist"
    return "both_feet"


def test_single_episode_interactive_button_parity_with_navigate_menu_episode():
    """Scripted /api/press sequence must match navigate_menu_episode bit-for-bit across 3 seeds."""
    acc = 0.45
    cm = uniform_accuracy_cm(acc)
    client = TestClient(create_app())

    for seed in PARITY_SEEDS:
        r_reset = client.post(
            "/api/reset",
            json={
                "mode": "free_play",
                "strategy": "learned_multi_cue",
                "seed": seed,
                "accuracy": acc,
                "room": "hallway",
                "hour_of_day": 14.0,
                "temp_c": 22.0,
                "light_pct": 50.0,
                "target_command": "Temp Up",
            },
        )
        assert r_reset.status_code == 200
        state = r_reset.json()
        target_rank = int(state["target_rank"])

        ref = navigate_menu_episode(
            target_rank=target_rank,
            menu_size=12,
            cm=cm,
            rng=np.random.default_rng(seed),
            budget=25,
        )

        while not state["navigation"]["episode_finished"]:
            action = _policy_action_from_state(state["navigation"], target_rank)
            r_press = client.post("/api/press", json={"action": action})
            assert r_press.status_code == 200
            state = r_press.json()

        nav = state["navigation"]
        assert nav["presses"] == ref["presses"]
        assert nav["wrong_executions"] == ref["wrong_executions"]
        assert nav["undone_executions"] == ref["undone_executions"]
        assert nav["completed"] == ref["completed"]


def test_multi_episode_interactive_parity_across_5_strategies_and_3_seeds():
    """Interactive /api/press + /api/next_episode matches evaluate_subject_on_household for all strategies."""
    frozen = load_frozen_config()
    prior = np.asarray(frozen.population_prior_reliabilities, dtype=np.float64)
    engine_cfg = frozen.to_engine_config(use_population_prior=True)
    acc = 0.55
    cm = uniform_accuracy_cm(acc)
    n_ep = 15
    hh_seed = 777
    scenario = "stationary_heterogeneous"

    hh = simulate_household(
        household_id=0,
        scenario=scenario,
        n_episodes=n_ep,
        menu_size=frozen.menu_size,
        n_noisy_cues=4,
        seed=hh_seed,
    )

    client = TestClient(create_app())

    for seed in PARITY_SEEDS:
        for strategy in STRATEGIES:
            ref = evaluate_subject_on_household(
                hh=hh,
                cm_counts=None,
                fixed_cm=cm,
                alpha=frozen.selected_alpha,
                prior_reliabilities=prior,
                engine_cfg=engine_cfg,
                budget=frozen.budget,
                n_bootstrap_cm=1,
                seed=seed,
                strategies=(strategy,),
            )
            st = client.post(
                "/api/reset",
                json={
                    "mode": "scenario",
                    "strategy": strategy,
                    "scenario": scenario,
                    "household_id": 0,
                    "household_seed": hh_seed,
                    "seed": seed,
                    "n_episodes": n_ep,
                    "accuracy": acc,
                },
            ).json()

            ep_presses = []
            ep_wrong = []
            ep_comp = []
            for ep_i in range(n_ep):
                while not st["navigation"]["episode_finished"]:
                    act = _policy_action_from_state(st["navigation"], int(st["target_rank"]))
                    st = client.post("/api/press", json={"action": act}).json()
                nav = st["navigation"]
                ep_presses.append(nav["presses"])
                ep_wrong.append(nav["wrong_executions"])
                ep_comp.append(nav["completed"])
                if ep_i < n_ep - 1:
                    st = client.post("/api/next_episode").json()

            assert np.allclose(ep_presses, ref[strategy]["presses_curve_by_episode"])
            assert np.allclose(ep_wrong, ref[strategy]["wrong_curve_by_episode"])
            assert np.allclose(ep_comp, ref[strategy]["completion_curve_by_episode"])
            assert np.isclose(np.mean(ep_presses), ref[strategy]["mean_presses_capped"])
            assert np.isclose(np.mean(ep_wrong), ref[strategy]["mean_wrong_executions"])
            assert np.isclose(np.mean(ep_comp), ref[strategy]["completion_rate"])


def test_empirical_counts_smoothing_parity_alpha_025():
    """Session cm_counts path matches build_smoothed_confusion_matrix(alpha=0.25) parity."""
    frozen = load_frozen_config()
    counts = np.array(
        [
            [12, 4, 4, 3],
            [3, 10, 5, 4],
            [4, 4, 11, 4],
            [3, 3, 4, 13],
        ],
        dtype=np.int64,
    )
    prior = np.asarray(frozen.population_prior_reliabilities, dtype=np.float64)
    engine_cfg = frozen.to_engine_config(use_population_prior=True)
    hh = simulate_household(0, scenario="abrupt_drift", n_episodes=12, menu_size=12, seed=888)
    ref = evaluate_subject_on_household(
        hh=hh,
        cm_counts=counts,
        fixed_cm=None,
        alpha=frozen.selected_alpha,
        prior_reliabilities=prior,
        engine_cfg=engine_cfg,
        budget=frozen.budget,
        n_bootstrap_cm=1,
        seed=42,
        strategies=("learned_multi_cue",),
    )

    sess = DemoSession(frozen_cfg=frozen)
    st = sess.reset(
        mode="scenario",
        strategy="learned_multi_cue",
        scenario="abrupt_drift",
        household_id=0,
        household_seed=888,
        seed=42,
        n_episodes=12,
        cm_counts=counts,
    )
    ep_presses = []
    ep_wrong = []
    for ep_i in range(12):
        while not st["navigation"]["episode_finished"]:
            st = sess.press(_policy_action_from_state(st["navigation"], int(st["target_rank"])))
        ep_presses.append(st["navigation"]["presses"])
        ep_wrong.append(st["navigation"]["wrong_executions"])
        if ep_i < 11:
            st = sess.next_episode()
    assert np.allclose(ep_presses, ref["learned_multi_cue"]["presses_curve_by_episode"])
    assert np.allclose(ep_wrong, ref["learned_multi_cue"]["wrong_curve_by_episode"])


def test_comparison_endpoint_parity_with_batch_evaluator():
    """POST /api/run_comparison matches batch evaluate_subject_on_household for 3 seeds."""
    frozen = load_frozen_config()
    prior = np.asarray(frozen.population_prior_reliabilities, dtype=np.float64)
    engine_cfg = frozen.to_engine_config(use_population_prior=True)
    acc = 0.4035
    cm = uniform_accuracy_cm(acc)
    hh_seed = 5042
    scenario = "misleading_cues"

    hh = simulate_household(
        household_id=0,
        scenario=scenario,
        n_episodes=frozen.n_episodes,
        menu_size=frozen.menu_size,
        n_noisy_cues=4,
        seed=hh_seed,
    )

    client = TestClient(create_app())
    client.post(
        "/api/reset",
        json={"mode": "scenario", "strategy": "learned_multi_cue", "scenario": scenario, "seed": 42, "accuracy": acc},
    )

    for seed in PARITY_SEEDS:
        ref = evaluate_subject_on_household(
            hh=hh,
            cm_counts=None,
            fixed_cm=cm,
            alpha=frozen.selected_alpha,
            prior_reliabilities=prior,
            engine_cfg=engine_cfg,
            budget=frozen.budget,
            n_bootstrap_cm=1,
            seed=seed,
            strategies=STRATEGIES,
        )
        cmp_res = client.post(
            "/api/run_comparison",
            json={"scenario": scenario, "household_id": 0, "household_seed": hh_seed, "seed": seed, "n_episodes": frozen.n_episodes},
        ).json()
        for row in cmp_res["strategies"]:
            st_name = row["strategy"]
            assert np.isclose(row["mean_presses_capped"], ref[st_name]["mean_presses_capped"])
            assert np.isclose(row["mean_wrong_executions"], ref[st_name]["mean_wrong_executions"])
            assert np.isclose(row["completion_rate"], ref[st_name]["completion_rate"])


def test_dev_subjects_forbidden_in_session_cm_loader():
    """DemoSession must reject Dev subjects (N_dev=32) if a subject ID is supplied."""
    sess = DemoSession()
    try:
        # S001 is in dev_subjects
        sess.reset(mode="scenario", strategy="learned_multi_cue", subject_id=1)
        raise AssertionError("Expected DemoStateError for Dev subject S001")
    except ValueError as exc:
        assert "dev subjects" in str(exc).lower() or "not in held-out" in str(exc).lower()
