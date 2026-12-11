"""Step E (Held-Out Test Once): Extract locked MI decoder OOF predictions on N_test = 73 subjects.

Refuses to run until Step C has explicitly written results/step_c_locked_decoder.json.
Keeps ALL N_test = 73 test subjects (no low-performer exclusion) and evaluates strictly once
using strict leave-one-run-out (LORO) CV + Dev-fitted frozen scalar calibration.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))

import json
import sys
import time

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.config import CLASS_NAMES, DATA_DIR, MASTER_SEED, RESULTS_DIR
from bci_study.decoders import run_subject_loro
from bci_study.eeg_data import load_subject_epochs
from bci_study.metrics import (
    apply_temperature,
    binomial_significant,
    expected_calibration_error,
    multiclass_brier_score,
    multiclass_log_loss,
    summarize_subject_metric,
)

TASKS = ("4class", "lr_2class", "ff_2class")
TASK_META = {
    "4class": {"n_classes": 4, "chance": 0.25, "uniform_brier": 0.75},
    "lr_2class": {"n_classes": 2, "chance": 0.50, "uniform_brier": 0.50},
    "ff_2class": {"n_classes": 2, "chance": 0.50, "uniform_brier": 0.50},
}


def main() -> int:
    mne.set_log_level("WARNING")
    lock_path = RESULTS_DIR / "step_c_locked_decoder.json"
    if not lock_path.exists():
        raise RuntimeError(f"Refusing to evaluate Held-Out Test: missing {lock_path}")

    locked = json.loads(lock_path.read_text(encoding="utf-8"))
    locked_decoder = locked["locked_decoder"]
    locked_regime = locked["locked_regime"]
    frozen_temps: dict[str, float] = locked["frozen_dev_temperatures"]
    if locked_regime != "within_subject_loro" or locked_decoder != "RiemTS+LR":
        raise NotImplementedError(
            f"Locked decoder ({locked_regime} / {locked_decoder}) requires dedicated extractor path."
        )

    out_npz = RESULTS_DIR / "step_e_test_decoder_oof.npz"
    if out_npz.exists():
        raise RuntimeError(
            f"{out_npz} already exists; held-out Test extraction may only run ONCE unless explicitly cleared."
        )

    splits = json.loads((RESULTS_DIR / "subject_splits.json").read_text(encoding="utf-8"))
    dev_set = set(splits["dev_subjects"])
    test_subjects: list[int] = splits["test_subjects"]
    assert len(dev_set & set(test_subjects)) == 0
    assert len(test_subjects) == 73

    t0 = time.perf_counter()
    print(
        f"Running locked {locked_decoder} ({locked_regime}) ONCE on all N_test={len(test_subjects)} subjects...",
        flush=True,
    )

    cache_dir = RESULTS_DIR / "step_e_test_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    per_subj_rows: list[dict] = []
    cm_4class_rows: list[dict] = []

    for idx, sid in enumerate(test_subjects, start=1):
        subj_cache = cache_dir / f"S{sid:03d}__RiemTS_LR.npz"
        if subj_cache.exists():
            sc = np.load(subj_cache)
            subj_data = {k: sc[k] for k in sc.files}
        else:
            ep = load_subject_epochs(sid, l_freq=8.0, h_freq=30.0, data_dir=DATA_DIR)
            subj_data = {}
            for task in TASKS:
                out = run_subject_loro(
                    ep,
                    decoder_name="RiemTS+LR",
                    task=task,
                    seed=MASTER_SEED,
                    riem_c=float(locked.get("riem_c", 0.05)),
                    fit_inner_temp=False,
                )
                subj_data[f"{task}__y_true"] = out.y_true
                subj_data[f"{task}__runs"] = out.runs
                subj_data[f"{task}__raw_logits"] = out.raw_logits
                subj_data[f"{task}__raw_probs"] = out.raw_probs
            tmp_sc = cache_dir / f"S{sid:03d}__RiemTS_LR.tmp.npz"
            np.savez(tmp_sc, **subj_data)
            tmp_sc.replace(subj_cache)

        for task in TASKS:
            y = subj_data[f"{task}__y_true"]
            runs = subj_data[f"{task}__runs"]
            raw_logits = subj_data[f"{task}__raw_logits"]
            raw_probs = subj_data[f"{task}__raw_probs"]
            temp = float(frozen_temps[task])
            cal_probs = apply_temperature(raw_logits, temp)
            y_pred = np.argmax(raw_probs, axis=1)
            n_correct = int(np.sum(y_pred == y))
            n_trials = int(len(y))
            meta = TASK_META[task]
            sig, binom_p = binomial_significant(n_correct, n_trials, chance=meta["chance"], alpha=0.05)

            br_raw = multiclass_brier_score(y, raw_probs, meta["n_classes"])
            br_cal = multiclass_brier_score(y, cal_probs, meta["n_classes"])
            per_subj_rows.append(
                {
                    "subject_id": sid,
                    "subject_code": f"S{sid:03d}",
                    "task": task,
                    "n_trials": n_trials,
                    "n_correct": n_correct,
                    "accuracy": float(n_correct / n_trials),
                    "chance": meta["chance"],
                    "binom_sig_p05": sig,
                    "binom_p_value": binom_p,
                    "brier_raw": br_raw,
                    "brier_cal": br_cal,
                    "brier_skill_cal": float(1.0 - br_cal / meta["uniform_brier"]),
                    "logloss_raw": multiclass_log_loss(y, raw_probs),
                    "logloss_cal": multiclass_log_loss(y, cal_probs),
                    "ece_raw": expected_calibration_error(y, raw_probs, n_bins=10),
                    "ece_cal": expected_calibration_error(y, cal_probs, n_bins=10),
                }
            )
            payload[f"S{sid:03d}__{task}__y_true"] = y
            payload[f"S{sid:03d}__{task}__y_pred"] = y_pred
            payload[f"S{sid:03d}__{task}__runs"] = runs
            payload[f"S{sid:03d}__{task}__raw_logits"] = raw_logits
            payload[f"S{sid:03d}__{task}__cal_probs"] = cal_probs

            if task == "4class":
                counts = np.zeros((4, 4), dtype=np.int64)
                for yt, yp in zip(y, y_pred):
                    counts[int(yt), int(yp)] += 1
                row_sums = np.maximum(counts.sum(axis=1), 1)
                recalls = np.diag(counts) / row_sums
                cm_4class_rows.append(
                    {
                        "subject_id": sid,
                        "subject_code": f"S{sid:03d}",
                        "accuracy": float(n_correct / n_trials),
                        **{f"recall_{cname}": float(recalls[i]) for i, cname in enumerate(CLASS_NAMES)},
                        **{f"err_{cname}": float(1.0 - recalls[i]) for i, cname in enumerate(CLASS_NAMES)},
                    }
                )
        if idx % 10 == 0 or idx == len(test_subjects):
            print(f"  [{idx}/{len(test_subjects)}] extracted ({time.perf_counter()-t0:.1f}s)", flush=True)

    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **payload)
    tmp_npz.replace(out_npz)

    per_df = pd.DataFrame(per_subj_rows)
    per_df.to_csv(RESULTS_DIR / "step_e_test_decoder_per_subject.csv", index=False)
    cm_df = pd.DataFrame(cm_4class_rows)
    cm_df.to_csv(RESULTS_DIR / "step_e_test_per_class_rates.csv", index=False)

    # Pooled confusion matrix + per-task summaries (with & without S089)
    task_summaries: list[dict] = []
    for task in TASKS:
        tdf = per_df[per_df["task"] == task]
        tdf_no89 = tdf[tdf["subject_id"] != 89]
        task_summaries.append(
            {
                "task": task,
                "n_subjects": len(tdf),
                "chance": TASK_META[task]["chance"],
                "n_binom_sig": int(tdf["binom_sig_p05"].sum()),
                "pct_binom_sig": float(100.0 * tdf["binom_sig_p05"].mean()),
                "accuracy": summarize_subject_metric(tdf["accuracy"].to_numpy(), seed=MASTER_SEED),
                "accuracy_excl_s089": summarize_subject_metric(tdf_no89["accuracy"].to_numpy(), seed=MASTER_SEED),
                "brier_cal": summarize_subject_metric(tdf["brier_cal"].to_numpy(), seed=MASTER_SEED),
                "brier_skill_cal": summarize_subject_metric(tdf["brier_skill_cal"].to_numpy(), seed=MASTER_SEED),
                "logloss_cal": summarize_subject_metric(tdf["logloss_cal"].to_numpy(), seed=MASTER_SEED),
                "ece_cal": summarize_subject_metric(tdf["ece_cal"].to_numpy(), seed=MASTER_SEED),
            }
        )

    pooled_counts = np.zeros((4, 4), dtype=np.int64)
    for sid in test_subjects:
        yt = payload[f"S{sid:03d}__4class__y_true"]
        yp = payload[f"S{sid:03d}__4class__y_pred"]
        for a, b in zip(yt, yp):
            pooled_counts[int(a), int(b)] += 1
    pooled_row_norm = pooled_counts / pooled_counts.sum(axis=1, keepdims=True)

    summary = {
        "n_test_subjects": len(test_subjects),
        "locked_decoder": locked_decoder,
        "locked_regime": locked_regime,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "task_summaries": task_summaries,
        "pooled_4class_counts": pooled_counts.tolist(),
        "pooled_4class_row_norm": pooled_row_norm.tolist(),
        "per_class_error_summary": {
            cname: summarize_subject_metric(cm_df[f"err_{cname}"].to_numpy(), seed=MASTER_SEED)
            for cname in CLASS_NAMES
        },
    }
    (RESULTS_DIR / "step_e_test_decoder_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done extracting Test OOF predictions in {summary['elapsed_s']}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
