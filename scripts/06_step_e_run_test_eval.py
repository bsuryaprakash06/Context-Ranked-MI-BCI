"""Step E (Held-Out Test Once): Evaluate frozen context engine across scenarios and sweeps.

Loads:
- results/step_e_frozen_config.json (Dev-tuned alpha, lr, cold-start prior)
- results/step_e_test_decoder_oof.npz (N_test = 73 empirical OOF confusion matrices)

Runs strictly ONCE across all 6 simulated scenarios, reports paired Wilcoxon + Holm
tests on N_test = 73, computes learning curves, with/without S089 sensitivity, synthetic
decoder-accuracy sweeps, and simulator sensitivity sweeps.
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

from bci_study.config import CLASS_NAMES, MASTER_SEED, RESULTS_DIR
from bci_study.context_engine import ContextEngineConfig, STRATEGIES
from bci_study.household_sim import simulate_household
from bci_study.metrics import holm_adjust, paired_wilcoxon_with_effects, summarize_subject_metric
from bci_study.mi_display_eval import (
    confusion_from_oof,
    evaluate_subject_on_household,
    uniform_accuracy_cm,
)

SCENARIOS = (
    "stationary_heterogeneous",
    "abrupt_drift",
    "gradual_drift",
    "misleading_cues",
    "uniform_cues",
    "very_noisy_home",
)

CONTRASTS = (
    ("learned_multi_cue", "fixed_menu"),
    ("learned_multi_cue", "device_state_only"),
    ("learned_multi_cue", "fixed_equal_weights"),
    ("learned_multi_cue", "oracle"),
    ("fixed_equal_weights", "device_state_only"),
)


def main() -> int:
    t0 = time.perf_counter()
    frozen = json.loads((RESULTS_DIR / "step_e_frozen_config.json").read_text(encoding="utf-8"))
    oof_path = RESULTS_DIR / "step_e_test_decoder_oof.npz"
    if not oof_path.exists():
        raise RuntimeError(f"Missing {oof_path}; run 05_step_e_extract_test_decoder.py first.")

    splits = json.loads((RESULTS_DIR / "subject_splits.json").read_text(encoding="utf-8"))
    dev_set = set(splits["dev_subjects"])
    test_subjects: list[int] = splits["test_subjects"]
    assert len(dev_set & set(test_subjects)) == 0
    assert len(test_subjects) == 73

    alpha = float(frozen["selected_alpha"])
    lr = float(frozen["selected_learning_rate"])
    budget = int(frozen["budget"])
    menu_size = int(frozen["menu_size"])
    n_episodes = int(frozen["n_episodes"])
    prior_rel = np.asarray(frozen["population_prior_reliabilities"], dtype=np.float64)
    engine_cfg = ContextEngineConfig(learning_rate=lr, use_population_prior=True)

    oof = np.load(oof_path)
    test_cms: dict[int, tuple[np.ndarray, float]] = {}
    for sid in test_subjects:
        yt = oof[f"S{sid:03d}__4class__y_true"]
        yp = oof[f"S{sid:03d}__4class__y_pred"]
        st = confusion_from_oof(sid, yt, yp, alpha=alpha)
        test_cms[sid] = (st.counts, st.decoder_accuracy)

    # Random pairing of Held-Out Test subjects to simulated test households (fixed seed 5042)
    rng_pair = np.random.default_rng(MASTER_SEED + 5000)
    n_boot = 25
    per_subj_rows: list[dict] = []
    curve_rows: list[dict] = []
    comp_rows: list[dict] = []
    scenario_summaries: list[dict] = []

    print(f"Evaluating N_test={len(test_subjects)} across {len(SCENARIOS)} scenarios (n_boot={n_boot})...", flush=True)

    for sc_idx, scen in enumerate(SCENARIOS):
        hh_seeds = rng_pair.integers(100_000, 9_999_999, size=len(test_subjects))
        perm_hh = rng_pair.permutation(len(test_subjects))
        curves_by_strat = {st: [] for st in STRATEGIES}
        wrong_curves_by_strat = {st: [] for st in STRATEGIES}
        rank_curves_by_strat = {st: [] for st in STRATEGIES}
        sc_rows = []

        for s_idx, sid in enumerate(test_subjects):
            hh_idx = int(perm_hh[s_idx])
            hh = simulate_household(
                household_id=hh_idx,
                scenario=scen,
                n_episodes=n_episodes,
                menu_size=menu_size,
                n_noisy_cues=4,
                seed=int(hh_seeds[hh_idx]),
            )
            counts, dec_acc = test_cms[sid]
            res = evaluate_subject_on_household(
                hh=hh,
                cm_counts=counts,
                fixed_cm=None,
                alpha=alpha,
                prior_reliabilities=prior_rel,
                engine_cfg=engine_cfg,
                budget=budget,
                n_bootstrap_cm=n_boot,
                seed=MASTER_SEED + 7000 + sc_idx * 1000 + s_idx,
                strategies=STRATEGIES,
            )
            for st in STRATEGIES:
                r = res[st]
                curves_by_strat[st].append(r["presses_curve_by_episode"])
                wrong_curves_by_strat[st].append(r["wrong_curve_by_episode"])
                rank_curves_by_strat[st].append(r["rank_curve_by_episode"])
                row = {
                    "scenario": scen,
                    "subject_id": sid,
                    "subject_code": f"S{sid:03d}",
                    "household_id": hh_idx,
                    "decoder_accuracy": dec_acc,
                    "strategy": st,
                    "mean_presses_capped": r["mean_presses_capped"],
                    "mean_presses_completed": r["mean_presses_completed"],
                    "completion_rate": r["completion_rate"],
                    "mean_wrong_executions": r["mean_wrong_executions"],
                    "mean_target_rank": r["mean_target_rank"],
                    **{
                        f"nav_err_{cname}": r["per_command_error_rates"][c_i]
                        for c_i, cname in enumerate(CLASS_NAMES)
                    },
                }
                per_subj_rows.append(row)
                sc_rows.append(row)

        sc_df = pd.DataFrame(sc_rows)
        for st in STRATEGIES:
            sdf = sc_df[sc_df["strategy"] == st].sort_values("subject_id")
            sdf_no89 = sdf[sdf["subject_id"] != 89]
            scenario_summaries.append(
                {
                    "scenario": scen,
                    "strategy": st,
                    "n_subjects": len(sdf),
                    "mean_presses_capped": summarize_subject_metric(sdf["mean_presses_capped"].to_numpy(), seed=MASTER_SEED),
                    "mean_presses_capped_excl_s089": summarize_subject_metric(
                        sdf_no89["mean_presses_capped"].to_numpy(), seed=MASTER_SEED
                    ),
                    "mean_presses_completed": summarize_subject_metric(
                        sdf["mean_presses_completed"].dropna().to_numpy(), seed=MASTER_SEED
                    ),
                    "completion_rate": summarize_subject_metric(sdf["completion_rate"].to_numpy(), seed=MASTER_SEED),
                    "mean_wrong_executions": summarize_subject_metric(
                        sdf["mean_wrong_executions"].to_numpy(), seed=MASTER_SEED
                    ),
                    "mean_target_rank": summarize_subject_metric(sdf["mean_target_rank"].to_numpy(), seed=MASTER_SEED),
                }
            )
            p_mat = np.stack(curves_by_strat[st], axis=0)
            w_mat = np.stack(wrong_curves_by_strat[st], axis=0)
            rk_mat = np.stack(rank_curves_by_strat[st], axis=0)
            for ep_i in range(n_episodes):
                curve_rows.append(
                    {
                        "scenario": scen,
                        "strategy": st,
                        "episode": ep_i + 1,
                        "presses_mean": float(np.mean(p_mat[:, ep_i])),
                        "presses_sd": float(np.std(p_mat[:, ep_i], ddof=1)),
                        "wrong_mean": float(np.mean(w_mat[:, ep_i])),
                        "rank_mean": float(np.mean(rk_mat[:, ep_i])),
                    }
                )

        # Paired Wilcoxon + Holm family per scenario & metric (N=73)
        for metric in ("mean_presses_capped", "mean_wrong_executions", "completion_rate", "mean_target_rank"):
            fam = []
            for st_a, st_b in CONTRASTS:
                xa = sc_df[sc_df["strategy"] == st_a].sort_values("subject_id")[metric].to_numpy()
                xb = sc_df[sc_df["strategy"] == st_b].sort_values("subject_id")[metric].to_numpy()
                w = paired_wilcoxon_with_effects(xa, xb)
                fam.append(
                    {
                        "scenario": scen,
                        "metric": metric,
                        "strategy_a": st_a,
                        "strategy_b": st_b,
                        "mean_a": float(np.mean(xa)),
                        "mean_b": float(np.mean(xb)),
                        **w,
                    }
                )
            for r, pa in zip(fam, holm_adjust([x["p_raw"] for x in fam])):
                r["p_holm"] = pa
                comp_rows.append(r)

        p_lmc = sc_df[sc_df["strategy"] == "learned_multi_cue"]["mean_presses_capped"].mean()
        p_eq = sc_df[sc_df["strategy"] == "fixed_equal_weights"]["mean_presses_capped"].mean()
        p_fix = sc_df[sc_df["strategy"] == "fixed_menu"]["mean_presses_capped"].mean()
        print(
            f"  Scenario {scen:25s} | fixed={p_fix:.3f} | equal={p_eq:.3f} | learned={p_lmc:.3f}",
            flush=True,
        )

    pd.DataFrame(per_subj_rows).to_csv(RESULTS_DIR / "step_e_test_per_subject.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(RESULTS_DIR / "step_e_test_learning_curves.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "step_e_test_comparisons.csv", index=False)

    # Synthetic decoder-accuracy sweep (0.25 to 0.95) across 40 test-seed simulated households
    print("Running synthetic decoder-accuracy sweep...", flush=True)
    syn_rows: list[dict] = []
    acc_grid = [0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    n_syn_hh = 40
    for acc_val in acc_grid:
        cm_syn = uniform_accuracy_cm(acc_val)
        strat_acc = {st: [] for st in STRATEGIES}
        for hh_i in range(n_syn_hh):
            hh = simulate_household(
                household_id=hh_i,
                scenario="stationary_heterogeneous",
                n_episodes=n_episodes,
                menu_size=menu_size,
                n_noisy_cues=4,
                seed=90_000 + hh_i,
            )
            res = evaluate_subject_on_household(
                hh=hh,
                cm_counts=None,
                fixed_cm=cm_syn,
                alpha=alpha,
                prior_reliabilities=prior_rel,
                engine_cfg=engine_cfg,
                budget=budget,
                n_bootstrap_cm=5,
                seed=95_000 + int(round(acc_val * 100)) + hh_i,
                strategies=STRATEGIES,
            )
            for st in STRATEGIES:
                strat_acc[st].append(res[st])
        for st in STRATEGIES:
            press = np.array([r["mean_presses_capped"] for r in strat_acc[st]])
            comp = np.array([r["completion_rate"] for r in strat_acc[st]])
            wrong = np.array([r["mean_wrong_executions"] for r in strat_acc[st]])
            syn_rows.append(
                {
                    "decoder_accuracy": acc_val,
                    "strategy": st,
                    "presses_mean": float(np.mean(press)),
                    "presses_sd": float(np.std(press, ddof=1)),
                    "completion_mean": float(np.mean(comp)),
                    "wrong_mean": float(np.mean(wrong)),
                }
            )
    pd.DataFrame(syn_rows).to_csv(RESULTS_DIR / "step_e_synthetic_accuracy_sweep.csv", index=False)

    # Simulator & hyperparameter sensitivity sweeps (using all 73 test subjects, n_boot=10)
    print("Running simulator sensitivity sweeps (menu_size, n_noisy_cues, lr, budget)...", flush=True)
    sens_rows: list[dict] = []

    def _run_sens_setting(setting_group: str, setting_val: str, m_sz: int, n_noisy: int, lr_val: float, b_max: int) -> None:
        cfg_s = ContextEngineConfig(learning_rate=lr_val, use_population_prior=True)
        # Re-map 7-cue population prior length cleanly
        vals_st = {st: [] for st in STRATEGIES}
        rng_s = np.random.default_rng(MASTER_SEED + 8888)
        s_seeds = rng_s.integers(500_000, 9_999_999, size=len(test_subjects))
        for s_idx, sid in enumerate(test_subjects):
            hh = simulate_household(
                household_id=s_idx,
                scenario="stationary_heterogeneous",
                n_episodes=n_episodes,
                menu_size=m_sz,
                n_noisy_cues=n_noisy,
                seed=int(s_seeds[s_idx]),
            )
            counts, _ = test_cms[sid]
            res = evaluate_subject_on_household(
                hh=hh,
                cm_counts=counts,
                fixed_cm=None,
                alpha=alpha,
                prior_reliabilities=prior_rel,
                engine_cfg=cfg_s,
                budget=b_max,
                n_bootstrap_cm=10,
                seed=MASTER_SEED + 9900 + s_idx,
                strategies=STRATEGIES,
            )
            for st in STRATEGIES:
                vals_st[st].append(res[st])
        for st in STRATEGIES:
            pr = np.array([x["mean_presses_capped"] for x in vals_st[st]])
            cp = np.array([x["completion_rate"] for x in vals_st[st]])
            wr = np.array([x["mean_wrong_executions"] for x in vals_st[st]])
            sens_rows.append(
                {
                    "group": setting_group,
                    "setting": setting_val,
                    "strategy": st,
                    "presses_mean": float(np.mean(pr)),
                    "presses_sd": float(np.std(pr, ddof=1)),
                    "completion_mean": float(np.mean(cp)),
                    "wrong_mean": float(np.mean(wr)),
                }
            )

    for m_sz in (8, 12, 16):
        _run_sens_setting("menu_size", str(m_sz), m_sz=m_sz, n_noisy=4, lr_val=lr, b_max=budget)
    for n_noisy in (0, 2, 4, 6):
        _run_sens_setting("n_noisy_cues", str(n_noisy), m_sz=menu_size, n_noisy=n_noisy, lr_val=lr, b_max=budget)
    for lr_val in (0.05, 0.12, 0.20, 0.35):
        _run_sens_setting("learning_rate", f"{lr_val:.2f}", m_sz=menu_size, n_noisy=4, lr_val=lr_val, b_max=budget)
    for b_max in (20, 25, 30):
        _run_sens_setting("budget", str(b_max), m_sz=menu_size, n_noisy=4, lr_val=lr, b_max=b_max)

    pd.DataFrame(sens_rows).to_csv(RESULTS_DIR / "step_e_sensitivity_sweeps.csv", index=False)

    out_summary = {
        "n_test_subjects": len(test_subjects),
        "frozen_config": frozen,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "scenario_summaries": scenario_summaries,
    }
    (RESULTS_DIR / "step_e_test_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\nStep E Held-Out Test evaluation complete in {out_summary['elapsed_s']}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
