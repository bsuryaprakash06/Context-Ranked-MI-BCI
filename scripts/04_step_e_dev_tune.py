"""Step E (Development Set Only): Fit cold-start population prior and tune context hyperparameters.

Strictly touches ONLY N_dev = 32 development subjects and disjoint simulated Dev households.
Saves frozen configuration to results/step_e_frozen_config.json before running Held-Out Test.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))

import json
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.config import MASTER_SEED, RESULTS_DIR
from bci_study.context_engine import ContextEngineConfig, fit_dev_population_prior
from bci_study.household_sim import CUE_NAMES, simulate_household
from bci_study.mi_display_eval import confusion_from_oof, evaluate_subject_on_household

DEV_TUNE_SCENARIOS = (
    "stationary_heterogeneous",
    "abrupt_drift",
    "misleading_cues",
    "uniform_cues",
)


def main() -> int:
    t0 = time.perf_counter()
    splits = json.loads((RESULTS_DIR / "subject_splits.json").read_text(encoding="utf-8"))
    dev_subjects: list[int] = splits["dev_subjects"]
    test_set: set[int] = set(splits["test_subjects"])
    assert len(set(dev_subjects) & test_set) == 0

    # Load Dev OOF 4-class predictions from locked-candidate RiemTS+LR cache
    cache_dir = RESULTS_DIR / "step_c_dev_cache"
    dev_oof: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for sid in dev_subjects:
        data = np.load(cache_dir / f"S{sid:03d}__RiemTS_LR.npz")
        y_true = data["4class__y_true"]
        y_pred = np.argmax(data["4class__raw_probs"], axis=1)
        dev_oof[sid] = (y_true, y_pred)

    # Fit cold-start population prior from simulated training households (disjoint seed 1042)
    prior_rel = fit_dev_population_prior(
        n_households=32,
        n_episodes=120,
        menu_size=12,
        n_noisy_cues=4,
        seed=1042,
    )

    # Pair Dev subjects randomly to simulated Dev tuning households (fixed seed 2042)
    rng_pair = np.random.default_rng(MASTER_SEED + 2000)
    hh_seeds = rng_pair.integers(10_000, 999_999, size=(len(DEV_TUNE_SCENARIOS), len(dev_subjects)))

    lrs = [0.05, 0.12, 0.20, 0.35]
    alphas = [0.25, 0.50, 1.00]
    budget = 25
    n_episodes = 120
    n_boot = 10

    grid_rows: list[dict] = []
    for alpha in alphas:
        cms = {
            sid: confusion_from_oof(sid, dev_oof[sid][0], dev_oof[sid][1], alpha=alpha).counts
            for sid in dev_subjects
        }
        for lr in lrs:
            cfg = ContextEngineConfig(learning_rate=lr, use_population_prior=True)
            press_vals = []
            comp_vals = []
            wrong_vals = []
            scen_means = {}
            for sc_idx, scen in enumerate(DEV_TUNE_SCENARIOS):
                sc_press = []
                for s_idx, sid in enumerate(dev_subjects):
                    hh = simulate_household(
                        household_id=int(s_idx),
                        scenario=scen,
                        n_episodes=n_episodes,
                        menu_size=12,
                        n_noisy_cues=4,
                        seed=int(hh_seeds[sc_idx, s_idx]),
                    )
                    res = evaluate_subject_on_household(
                        hh=hh,
                        cm_counts=cms[sid],
                        fixed_cm=None,
                        alpha=alpha,
                        prior_reliabilities=prior_rel,
                        engine_cfg=cfg,
                        budget=budget,
                        n_bootstrap_cm=n_boot,
                        seed=MASTER_SEED + sc_idx * 100 + s_idx,
                        strategies=("learned_multi_cue",),
                    )["learned_multi_cue"]
                    press_vals.append(res["mean_presses_capped"])
                    comp_vals.append(res["completion_rate"])
                    wrong_vals.append(res["mean_wrong_executions"])
                    sc_press.append(res["mean_presses_capped"])
                scen_means[scen] = float(np.mean(sc_press))

            row = {
                "alpha": alpha,
                "learning_rate": lr,
                "mean_presses_capped": float(np.mean(press_vals)),
                "mean_completion_rate": float(np.mean(comp_vals)),
                "mean_wrong_executions": float(np.mean(wrong_vals)),
                **{f"press_{k}": v for k, v in scen_means.items()},
            }
            grid_rows.append(row)
            print(
                f"Dev grid alpha={alpha:.2f} lr={lr:.2f} | "
                f"press={row['mean_presses_capped']:.3f} | comp={row['mean_completion_rate']:.3f} | "
                f"wrong={row['mean_wrong_executions']:.3f}",
                flush=True,
            )

    grid_df = pd.DataFrame(grid_rows).sort_values("mean_presses_capped", ascending=True)
    grid_df.to_csv(RESULTS_DIR / "step_e_dev_tuning_grid.csv", index=False)

    best = grid_df.iloc[0].to_dict()
    best_alpha = float(best["alpha"])
    best_lr = float(best["learning_rate"])

    # Also check cold-start contribution of population prior on Dev (first 15 episodes)
    cold_rows: list[dict] = []
    cms_best = {
        sid: confusion_from_oof(sid, dev_oof[sid][0], dev_oof[sid][1], alpha=best_alpha).counts
        for sid in dev_subjects
    }
    for use_prior in (True, False):
        cfg = ContextEngineConfig(learning_rate=best_lr, use_population_prior=use_prior)
        early_press = []
        full_press = []
        for s_idx, sid in enumerate(dev_subjects):
            hh = simulate_household(
                household_id=int(s_idx),
                scenario="stationary_heterogeneous",
                n_episodes=n_episodes,
                menu_size=12,
                n_noisy_cues=4,
                seed=int(hh_seeds[0, s_idx]),
            )
            res = evaluate_subject_on_household(
                hh=hh,
                cm_counts=cms_best[sid],
                fixed_cm=None,
                alpha=best_alpha,
                prior_reliabilities=prior_rel,
                engine_cfg=cfg,
                budget=budget,
                n_bootstrap_cm=n_boot,
                seed=MASTER_SEED + s_idx,
                strategies=("learned_multi_cue",),
            )["learned_multi_cue"]
            early_press.append(float(np.mean(res["presses_curve_by_episode"][:15])))
            full_press.append(res["mean_presses_capped"])
        cold_rows.append(
            {
                "use_population_prior": use_prior,
                "early15_mean_presses": float(np.mean(early_press)),
                "full120_mean_presses": float(np.mean(full_press)),
            }
        )

    frozen = {
        "n_dev_subjects": len(dev_subjects),
        "dev_tuning_elapsed_s": round(time.perf_counter() - t0, 2),
        "cue_names": list(CUE_NAMES),
        "population_prior_reliabilities": [float(x) for x in prior_rel],
        "selected_alpha": best_alpha,
        "selected_learning_rate": best_lr,
        "budget": budget,
        "menu_size": 12,
        "n_episodes": n_episodes,
        "cold_start_dev_ablation": cold_rows,
        "best_grid_row": best,
    }
    (RESULTS_DIR / "step_e_frozen_config.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    print(f"\nFrozen Dev config: alpha={best_alpha}, lr={best_lr}, elapsed={frozen['dev_tuning_elapsed_s']}s", flush=True)
    print(f"Population prior: {dict(zip(CUE_NAMES, [round(float(x), 3) for x in prior_rel]))}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
