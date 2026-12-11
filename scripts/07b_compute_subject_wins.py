"""Compute subject win counts ('k of 73 favored') and paired diff 95% CIs from saved Step E CSV.

Strictly reads results/step_e_test_per_subject.csv (no re-simulation or test re-extraction).
Saves results/step_e_subject_win_counts.csv and prints summary for paper/verification.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.config import MASTER_SEED, RESULTS_DIR
from bci_study.metrics import bootstrap_ci_mean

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
    df = pd.read_csv(RESULTS_DIR / "step_e_test_per_subject.csv")
    comp_df = pd.read_csv(RESULTS_DIR / "step_e_test_comparisons.csv")

    rows: list[dict] = []
    for scen in SCENARIOS:
        sdf = df[df["scenario"] == scen]
        for metric, lower_better in (
            ("mean_presses_capped", True),
            ("mean_wrong_executions", True),
            ("completion_rate", False),
        ):
            for st_a, st_b in CONTRASTS:
                xa = sdf[sdf["strategy"] == st_a].sort_values("subject_id")[metric].to_numpy()
                xb = sdf[sdf["strategy"] == st_b].sort_values("subject_id")[metric].to_numpy()
                diff = xa - xb
                if lower_better:
                    k_favored = int(np.sum(xa < xb))
                    k_tied = int(np.sum(xa == xb))
                else:
                    k_favored = int(np.sum(xa > xb))
                    k_tied = int(np.sum(xa == xb))
                ci_lo, ci_hi = bootstrap_ci_mean(diff, n_resamples=10000, seed=MASTER_SEED)
                match = comp_df[
                    (comp_df["scenario"] == scen)
                    & (comp_df["metric"] == metric)
                    & (comp_df["strategy_a"] == st_a)
                    & (comp_df["strategy_b"] == st_b)
                ].iloc[0]
                rows.append(
                    {
                        "scenario": scen,
                        "metric": metric,
                        "strategy_a": st_a,
                        "strategy_b": st_b,
                        "n_subjects": len(xa),
                        "k_a_favored": k_favored,
                        "k_tied": k_tied,
                        "pct_a_favored": float(100.0 * k_favored / len(xa)),
                        "mean_a": float(np.mean(xa)),
                        "mean_b": float(np.mean(xb)),
                        "mean_diff": float(np.mean(diff)),
                        "diff_ci95_lo": ci_lo,
                        "diff_ci95_hi": ci_hi,
                        "cohens_dz": float(match["cohens_dz"]),
                        "rank_biserial_r": float(match["rank_biserial_r"]),
                        "p_holm": float(match["p_holm"]),
                    }
                )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_DIR / "step_e_subject_win_counts.csv", index=False)

    # Also check cold-start and S089 per-subject stats for Step E
    s089_rows = df[(df["subject_id"] == 89) & (df["scenario"] == "stationary_heterogeneous")]
    dec_per = pd.read_csv(RESULTS_DIR / "step_e_test_decoder_per_subject.csv")
    s089_dec = dec_per[dec_per["subject_id"] == 89]
    print("S089 held-out 4class/2class acc:", s089_dec[["task", "accuracy"]].to_dict("records"))
    print("S089 stationary_heterogeneous:", s089_rows[["strategy", "mean_presses_capped", "completion_rate"]].to_dict("records"))
    print("\n=== k of 73 Subjects Favored (mean_presses_capped) ===")
    p_sub = out_df[out_df["metric"] == "mean_presses_capped"]
    for _, r in p_sub.iterrows():
        print(
            f"{r['scenario']:24s} | {r['strategy_a']:19s} vs {r['strategy_b']:19s} | "
            f"k={int(r['k_a_favored'])}/73 | diff={r['mean_diff']:+.3f} "
            f"[{r['diff_ci95_lo']:+.3f}, {r['diff_ci95_hi']:+.3f}] | dz={r['cohens_dz']:+.2f} | r_rb={r['rank_biserial_r']:+.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
