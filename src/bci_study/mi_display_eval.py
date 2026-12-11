"""Motor-imagery display navigation evaluator with empirical confusion matrices (Step E).

Important Modeling Assumptions (documented explicitly in paper Limitations & PLAN.md):
1. Confusion matrices C_s are built strictly from out-of-fold decoder predictions per subject
   with symmetric Dirichlet/Laplace smoothing alpha > 0 so unseen transitions have non-zero mass.
2. Simulated MI navigation steps draw decoded classes independently conditioned on the intended
   action (independent-error assumption), ignoring sequential fatigue or inter-trial carryover.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bci_study.context_engine import ContextEngineConfig, OnlineContextRanker, STRATEGIES
from bci_study.household_sim import HouseholdScenarioConfig, build_cue_likelihood_tables


@dataclass
class SubjectConfusionStats:
    """Empirical and smoothed 4x4 MI confusion statistics for one subject."""

    subject_id: int
    counts: np.ndarray  # shape (4, 4), int64 [true, pred]
    smoothed_cm: np.ndarray  # shape (4, 4), row-stochastic
    decoder_accuracy: float
    per_class_recall: np.ndarray  # shape (4,)


def build_smoothed_confusion_matrix(
    counts: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Apply symmetric Dirichlet/Laplace smoothing per true-class row."""
    if alpha <= 0.0:
        raise ValueError("Dirichlet smoothing alpha must be strictly positive.")
    num = counts.astype(np.float64) + float(alpha)
    return num / num.sum(axis=1, keepdims=True)


def confusion_from_oof(
    subject_id: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 0.5,
) -> SubjectConfusionStats:
    """Construct raw count matrix and smoothed 4x4 CM from out-of-fold predictions."""
    counts = np.zeros((4, 4), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        counts[int(yt), int(yp)] += 1
    cm = build_smoothed_confusion_matrix(counts, alpha=alpha)
    acc = float(np.mean(y_true == y_pred))
    row_sums = np.maximum(counts.sum(axis=1), 1)
    recall = np.diag(counts) / row_sums
    return SubjectConfusionStats(
        subject_id=subject_id,
        counts=counts,
        smoothed_cm=cm,
        decoder_accuracy=acc,
        per_class_recall=recall,
    )


def bootstrap_smoothed_cm(
    counts: np.ndarray,
    alpha: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Resample each true-class row multinomially from empirical counts, then smooth."""
    boot_counts = np.zeros_like(counts)
    for r_idx in range(counts.shape[0]):
        n_r = int(counts[r_idx].sum())
        if n_r > 0:
            probs = counts[r_idx] / float(n_r)
            boot_counts[r_idx] = rng.multinomial(n_r, probs)
    return build_smoothed_confusion_matrix(boot_counts, alpha=alpha)


def uniform_accuracy_cm(acc: float) -> np.ndarray:
    """Construct a synthetic symmetric 4x4 confusion matrix with diagonal acc."""
    if not (0.25 <= acc <= 1.0):
        raise ValueError(f"Synthetic 4-class accuracy must lie in [0.25, 1.0], got {acc}")
    off = (1.0 - acc) / 3.0
    cm = np.full((4, 4), off, dtype=np.float64)
    np.fill_diagonal(cm, acc)
    return cm


def navigate_menu_episode(
    target_rank: int,
    menu_size: int,
    cm: np.ndarray,
    rng: np.random.Generator,
    budget: int = 25,
) -> dict:
    """Simulate one MI menu navigation episode under independent decoder errors.

    MI command mapping (fixed across all sessions):
        0 = left_fist  -> cursor up (pos - 1)
        1 = right_fist -> cursor down (pos + 1)
        2 = both_fists -> cancel / undo pending wrong execution
        3 = both_feet  -> select current highlighted item
    """
    pos = 0
    pending_undo = False
    presses = 0
    wrong_executions = 0
    undone_executions = 0
    completed = False

    intent_counts = [0, 0, 0, 0]
    error_counts = [0, 0, 0, 0]
    c0_0, c0_1, c0_2 = float(cm[0, 0]), float(cm[0, 0] + cm[0, 1]), float(cm[0, 0] + cm[0, 1] + cm[0, 2])
    c1_0, c1_1, c1_2 = float(cm[1, 0]), float(cm[1, 0] + cm[1, 1]), float(cm[1, 0] + cm[1, 1] + cm[1, 2])
    c2_0, c2_1, c2_2 = float(cm[2, 0]), float(cm[2, 0] + cm[2, 1]), float(cm[2, 0] + cm[2, 1] + cm[2, 2])
    c3_0, c3_1, c3_2 = float(cm[3, 0]), float(cm[3, 0] + cm[3, 1]), float(cm[3, 0] + cm[3, 1] + cm[3, 2])
    cdfs = ((c0_0, c0_1, c0_2), (c1_0, c1_1, c1_2), (c2_0, c2_1, c2_2), (c3_0, c3_1, c3_2))
    max_pos = menu_size - 1
    u_list = rng.random(budget).tolist()

    for step_i in range(budget):
        if pending_undo:
            intended = 2  # both_fists: cancel/undo
        elif pos < target_rank:
            intended = 1  # right_fist: down
        elif pos > target_rank:
            intended = 0  # left_fist: up
        else:
            intended = 3  # both_feet: select

        u = u_list[step_i]
        t0, t1, t2 = cdfs[intended]
        if u < t0:
            decoded = 0
        elif u < t1:
            decoded = 1
        elif u < t2:
            decoded = 2
        else:
            decoded = 3

        presses += 1
        intent_counts[intended] += 1
        if decoded != intended:
            error_counts[intended] += 1

        if pending_undo:
            if decoded == 2:
                pending_undo = False
                undone_executions += 1
            elif decoded == 3:
                wrong_executions += 1
        else:
            if decoded == 0:
                if pos > 0:
                    pos -= 1
            elif decoded == 1:
                if pos < max_pos:
                    pos += 1
            elif decoded == 3:
                if pos == target_rank:
                    completed = True
                    break
                wrong_executions += 1
                pending_undo = True

    return {
        "presses": presses,
        "completed": completed,
        "wrong_executions": wrong_executions,
        "undone_executions": undone_executions,
        "unrecovered_wrong": wrong_executions - undone_executions,
        "intent_counts": np.asarray(intent_counts, dtype=np.int64),
        "error_counts": np.asarray(error_counts, dtype=np.int64),
    }


def evaluate_subject_on_household(
    hh: HouseholdScenarioConfig,
    cm_counts: np.ndarray | None,
    fixed_cm: np.ndarray | None,
    alpha: float,
    prior_reliabilities: np.ndarray,
    engine_cfg: ContextEngineConfig,
    budget: int = 25,
    n_bootstrap_cm: int = 1,
    seed: int = 42,
    strategies: tuple[str, ...] = STRATEGIES,
) -> dict[str, dict]:
    """Run all requested strategies over a household episode stream with optional CM bootstrap.

    Either `cm_counts` (subject empirical 4x4 counts -> optional bootstrap + alpha smoothing)
    or `fixed_cm` (deterministic synthetic matrix) must be provided.
    """
    if cm_counts is None and fixed_cm is None:
        raise ValueError("Provide either cm_counts or fixed_cm.")
    rng = np.random.default_rng(seed)
    m_cnt = len(hh.commands)
    n_ep = len(hh.true_intents)
    tables = build_cue_likelihood_tables(hh.commands)

    results: dict[str, dict] = {}
    for strategy in strategies:
        presses_arr = np.zeros((n_bootstrap_cm, n_ep), dtype=np.float64)
        comp_arr = np.zeros((n_bootstrap_cm, n_ep), dtype=bool)
        wrong_arr = np.zeros((n_bootstrap_cm, n_ep), dtype=np.float64)
        rank_arr = np.zeros((n_bootstrap_cm, n_ep), dtype=np.float64)
        intent_tot = np.zeros(4, dtype=np.int64)
        error_tot = np.zeros(4, dtype=np.int64)

        static_ranks: list[int] | None = None
        if strategy != "learned_multi_cue":
            static_ranker = OnlineContextRanker(
                strategy=strategy,
                commands=hh.commands,
                cfg=engine_cfg,
                prior_reliabilities=prior_reliabilities,
                tables=tables,
            )
            static_ranks = [
                static_ranker.target_rank(hh.cue_observations[t], int(hh.true_intents[t]), hh=hh, trial_idx=t)
                for t in range(n_ep)
            ]

        for b_idx in range(n_bootstrap_cm):
            if fixed_cm is not None:
                cm = fixed_cm
            elif n_bootstrap_cm == 1:
                cm = build_smoothed_confusion_matrix(cm_counts, alpha=alpha)
            else:
                cm = bootstrap_smoothed_cm(cm_counts, alpha=alpha, rng=rng)

            ranker = None
            if strategy == "learned_multi_cue":
                ranker = OnlineContextRanker(
                    strategy=strategy,
                    commands=hh.commands,
                    cfg=engine_cfg,
                    prior_reliabilities=prior_reliabilities,
                    tables=tables,
                )

            for t in range(n_ep):
                x_t = hh.cue_observations[t]
                y_true = int(hh.true_intents[t])
                if static_ranks is not None:
                    target_rank = static_ranks[t]
                else:
                    target_rank = ranker.target_rank(x_t, y_true, hh=hh, trial_idx=t)

                ep_out = navigate_menu_episode(
                    target_rank=target_rank,
                    menu_size=m_cnt,
                    cm=cm,
                    rng=rng,
                    budget=budget,
                )
                presses_arr[b_idx, t] = ep_out["presses"]
                comp_arr[b_idx, t] = ep_out["completed"]
                wrong_arr[b_idx, t] = ep_out["wrong_executions"]
                rank_arr[b_idx, t] = target_rank + 1  # 1-indexed rank for interpretability
                intent_tot += ep_out["intent_counts"]
                error_tot += ep_out["error_counts"]

                if ranker is not None:
                    ranker.update(x_t, confirmed_cmd_idx=y_true, completed=ep_out["completed"])

        comp_press = presses_arr[comp_arr]
        cmd_err_rates = np.where(intent_tot > 0, error_tot / np.maximum(intent_tot, 1), np.nan)
        results[strategy] = {
            "mean_presses_capped": float(np.mean(presses_arr)),
            "mean_presses_completed": float(np.mean(comp_press)) if comp_press.size > 0 else float("nan"),
            "completion_rate": float(np.mean(comp_arr)),
            "mean_wrong_executions": float(np.mean(wrong_arr)),
            "mean_target_rank": float(np.mean(rank_arr)),
            "presses_curve_by_episode": np.mean(presses_arr, axis=0),
            "wrong_curve_by_episode": np.mean(wrong_arr, axis=0),
            "completion_curve_by_episode": np.mean(comp_arr, axis=0),
            "rank_curve_by_episode": np.mean(rank_arr, axis=0),
            "per_command_error_rates": cmd_err_rates.tolist(),
            "per_command_intents": intent_tot.tolist(),
        }

    return results
