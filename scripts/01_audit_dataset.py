"""Step B: Audit downloaded PhysioNet EEGMMIDB imagery runs, document exclusions, and lock Dev/Test split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from scipy.stats import binomtest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.config import DATA_DIR, RESULTS_DIR
from bci_study.data_audit import audit_all_subjects


def exact_binomial_threshold(n_trials: int, p0: float, alpha: float = 0.05) -> dict:
    """Return smallest k such that one-sided Binom(n_trials, p0) >= k has p < alpha."""
    for k in range(1, n_trials + 1):
        pval = float(binomtest(k, n_trials, p0, alternative="greater").pvalue)
        if pval < alpha:
            return {
                "n_trials": int(n_trials),
                "chance": float(p0),
                "alpha": float(alpha),
                "min_correct": int(k),
                "threshold_accuracy": float(k / n_trials),
                "exact_p_value": pval,
            }
    return {
        "n_trials": int(n_trials),
        "chance": float(p0),
        "alpha": float(alpha),
        "min_correct": int(n_trials),
        "threshold_accuracy": 1.0,
        "exact_p_value": float(binomtest(n_trials, n_trials, p0, alternative="greater").pvalue),
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    subject_df, run_df, summary = audit_all_subjects(data_dir=DATA_DIR)

    # Add exact binomial thresholds for each subject's 4-class and within-block trial counts
    subject_df["binom_4class_thresh_acc"] = [
        exact_binomial_threshold(int(n), 0.25)["threshold_accuracy"] if n > 0 else None
        for n in subject_df["total_trials_4s_open"]
    ]
    subject_df["binom_lr_thresh_acc"] = [
        exact_binomial_threshold(int(n1 + n2), 0.50)["threshold_accuracy"] if (n1 + n2) > 0 else None
        for n1, n2 in zip(subject_df["n_left_4s_open"], subject_df["n_right_4s_open"])
    ]
    subject_df["binom_ff_thresh_acc"] = [
        exact_binomial_threshold(int(n1 + n2), 0.50)["threshold_accuracy"] if (n1 + n2) > 0 else None
        for n1, n2 in zip(subject_df["n_fists_4s_open"], subject_df["n_feet_4s_open"])
    ]

    subject_df.to_csv(RESULTS_DIR / "subject_audit.csv", index=False)
    run_df.to_csv(RESULTS_DIR / "run_audit.csv", index=False)
    pd.DataFrame(summary["exclusions"]).to_csv(RESULTS_DIR / "exclusions.csv", index=False)

    # Compute descriptive stats over included subjects
    inc_df = subject_df[subject_df["included"]]
    summary["included_trial_stats"] = {
        "total_trials_4s_open_min": int(inc_df["total_trials_4s_open"].min()),
        "total_trials_4s_open_median": float(inc_df["total_trials_4s_open"].median()),
        "total_trials_4s_open_max": int(inc_df["total_trials_4s_open"].max()),
        "total_trials_4s_closed_min": int(inc_df["total_trials_4s_closed"].min()),
        "total_trials_4s_closed_median": float(inc_df["total_trials_4s_closed"].median()),
        "total_trials_4s_closed_max": int(inc_df["total_trials_4s_closed"].max()),
        "per_class_4s_open_min": {
            "left_fist": int(inc_df["n_left_4s_open"].min()),
            "right_fist": int(inc_df["n_right_4s_open"].min()),
            "both_fists": int(inc_df["n_fists_4s_open"].min()),
            "both_feet": int(inc_df["n_feet_4s_open"].min()),
        },
        "per_class_4s_open_max": {
            "left_fist": int(inc_df["n_left_4s_open"].max()),
            "right_fist": int(inc_df["n_right_4s_open"].max()),
            "both_fists": int(inc_df["n_fists_4s_open"].max()),
            "both_feet": int(inc_df["n_feet_4s_open"].max()),
        },
        "per_class_4s_open_mean": {
            "left_fist": float(inc_df["n_left_4s_open"].mean()),
            "right_fist": float(inc_df["n_right_4s_open"].mean()),
            "both_fists": float(inc_df["n_fists_4s_open"].mean()),
            "both_feet": float(inc_df["n_feet_4s_open"].mean()),
        },
        "binomial_thresholds": {
            "four_class_n90": exact_binomial_threshold(90, 0.25),
            "within_block_2class_n45": exact_binomial_threshold(45, 0.50),
        },
    }

    (RESULTS_DIR / "dataset_audit.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    (RESULTS_DIR / "subject_splits.json").write_text(
        json.dumps(
            {
                "master_seed": summary["master_seed"],
                "dev_fraction": summary["dev_fraction"],
                "n_included": summary["n_included"],
                "n_dev": summary["n_dev"],
                "n_test": summary["n_test"],
                "dev_subjects": summary["dev_subjects"],
                "test_subjects": summary["test_subjects"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Total subjects audited: {summary['n_total_subjects']}")
    print(f"Included: {summary['n_included']} | Excluded: {summary['n_excluded']}")
    print(f"Dev split: {summary['n_dev']} | Held-out Test split: {summary['n_test']}")
    print("\nExcluded subjects:")
    for exc in summary["exclusions"]:
        print(f"  {exc['subject_code']}: {exc['reasons']}")
    print("\nIncluded trial stats (4s open window [0, 3.99375]s):")
    print(json.dumps(summary["included_trial_stats"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
