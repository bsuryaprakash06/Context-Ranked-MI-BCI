"""Save like-for-like pooled and per-subject mean ECE for dev (N=32) and test (N=73).

Creates results/step_e_ece_comparison.json without modifying any existing result files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.config import RESULTS_DIR
from bci_study.metrics import expected_calibration_error


def main() -> int:
    locked = json.loads((RESULTS_DIR / "step_c_locked_decoder.json").read_text(encoding="utf-8"))
    dev_sum = json.loads((RESULTS_DIR / "step_c_dev_summary.json").read_text(encoding="utf-8"))
    splits = json.loads((RESULTS_DIR / "subject_splits.json").read_text(encoding="utf-8"))
    test_subjects: list[int] = splits["test_subjects"]
    oof = np.load(RESULTS_DIR / "step_e_test_decoder_oof.npz")

    dev_map = {(r["decoder"], r["task"]): r for r in dev_sum["summaries"]}
    tasks = ("4class", "lr_2class", "ff_2class")
    out: dict = {
        "n_bins": 10,
        "locked_decoder": locked["locked_decoder"],
        "locked_regime": locked["locked_regime"],
        "n_dev_subjects": len(splits["dev_subjects"]),
        "n_test_subjects": len(test_subjects),
        "tasks": {},
    }

    for task in tasks:
        dev_rec = dev_map[("RiemTS+LR", task)]
        ys = np.concatenate([oof[f"S{sid:03d}__{task}__y_true"] for sid in test_subjects])
        ps = np.concatenate([oof[f"S{sid:03d}__{task}__cal_probs"] for sid in test_subjects])
        per_subj = [
            expected_calibration_error(
                oof[f"S{sid:03d}__{task}__y_true"],
                oof[f"S{sid:03d}__{task}__cal_probs"],
                n_bins=10,
            )
            for sid in test_subjects
        ]
        out["tasks"][task] = {
            "frozen_dev_temperature": float(locked["frozen_dev_temperatures"][task]),
            "n_test_trials_pooled": int(len(ys)),
            "dev_pooled_ece_cal": float(dev_rec["pooled_ece_dev_loso_temp"]),
            "dev_per_subject_mean_ece_cal": float(dev_rec["ece_dev_loso_temp"]["mean"]),
            "dev_per_subject_sd_ece_cal": float(dev_rec["ece_dev_loso_temp"]["sd"]),
            "dev_pooled_ece_raw": float(dev_rec["pooled_ece_raw"]),
            "dev_per_subject_mean_ece_raw": float(dev_rec["ece_raw"]["mean"]),
            "test_pooled_ece_cal": float(expected_calibration_error(ys, ps, n_bins=10)),
            "test_per_subject_mean_ece_cal": float(np.mean(per_subj)),
            "test_per_subject_sd_ece_cal": float(np.std(per_subj, ddof=1)),
        }

    out_path = RESULTS_DIR / "step_e_ece_comparison.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print(json.dumps(out["tasks"]["4class"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
