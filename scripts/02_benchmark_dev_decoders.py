"""Step C: Benchmark CSP+LDA, Riemannian TS+LR, and EEGNet on Development subjects only."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.config import DATA_DIR, MASTER_SEED, RESULTS_DIR
from bci_study.decoders import LOROOutput, compute_loso_dev_temperature_probs, run_subject_loro
from bci_study.eeg_data import load_subject_epochs
from bci_study.metrics import (
    binomial_significant,
    expected_calibration_error,
    holm_adjust,
    multiclass_brier_score,
    multiclass_log_loss,
    paired_wilcoxon_with_effects,
    summarize_subject_metric,
)

DECODERS = ("CSP+LDA", "RiemTS+LR", "EEGNet")
TASKS = ("4class", "lr_2class", "ff_2class")
TASK_META = {
    "4class": {"n_classes": 4, "chance": 0.25, "uniform_brier": 0.75},
    "lr_2class": {"n_classes": 2, "chance": 0.50, "uniform_brier": 0.50},
    "ff_2class": {"n_classes": 2, "chance": 0.50, "uniform_brier": 0.50},
}


def _brier_skill(brier: float, uniform_brier: float) -> float:
    return float(1.0 - (brier / uniform_brier))


def _worker_init(torch_threads: int) -> None:
    mne.set_log_level("WARNING")
    import torch

    torch.set_num_threads(torch_threads)


def _process_subject_decoder(subject_id: int, decoder_name: str, cache_dir: Path) -> tuple[int, str, float]:
    """Run all 3 tasks for one (subject_id, decoder_name) and cache atomically."""
    safe_name = decoder_name.replace("+", "_")
    cache_file = cache_dir / f"S{subject_id:03d}__{safe_name}.npz"
    if cache_file.exists():
        return subject_id, decoder_name, 0.0

    t0 = time.perf_counter()
    if decoder_name == "EEGNet":
        ep = load_subject_epochs(subject_id, l_freq=4.0, h_freq=38.0, data_dir=DATA_DIR)
    else:
        ep = load_subject_epochs(subject_id, l_freq=8.0, h_freq=30.0, data_dir=DATA_DIR)

    fit_in = decoder_name in ("CSP+LDA", "RiemTS+LR")
    payload: dict[str, np.ndarray] = {}
    for task in TASKS:
        out = run_subject_loro(
            ep,
            decoder_name=decoder_name,
            task=task,
            seed=MASTER_SEED,
            fit_inner_temp=fit_in,
        )
        payload[f"{task}__y_true"] = out.y_true
        payload[f"{task}__runs"] = out.runs
        payload[f"{task}__raw_logits"] = out.raw_logits
        payload[f"{task}__raw_probs"] = out.raw_probs
        payload[f"{task}__inner_temp_probs"] = out.inner_temp_probs
        payload[f"{task}__inner_temps"] = np.asarray(out.inner_temperatures, dtype=np.float64)

    tmp_file = cache_dir / f"S{subject_id:03d}__{safe_name}.tmp.npz"
    np.savez(tmp_file, **payload)
    tmp_file.replace(cache_file)
    return subject_id, decoder_name, time.perf_counter() - t0


def _load_cached_outputs(
    dev_subjects: list[int],
    decoders: tuple[str, ...],
    cache_dir: Path,
) -> dict[tuple[str, str], list[LOROOutput]]:
    grouped: dict[tuple[str, str], list[LOROOutput]] = {
        (dec, task): [] for dec in decoders for task in TASKS
    }
    for sid in dev_subjects:
        for dec in decoders:
            safe_name = dec.replace("+", "_")
            data = np.load(cache_dir / f"S{sid:03d}__{safe_name}.npz")
            for task in TASKS:
                grouped[(dec, task)].append(
                    LOROOutput(
                        subject_id=sid,
                        decoder_name=dec,
                        task=task,
                        y_true=data[f"{task}__y_true"],
                        runs=data[f"{task}__runs"],
                        raw_logits=data[f"{task}__raw_logits"],
                        raw_probs=data[f"{task}__raw_probs"],
                        inner_temp_probs=data[f"{task}__inner_temp_probs"],
                        inner_temperatures=data[f"{task}__inner_temps"].tolist(),
                    )
                )
    return grouped


def _run_decoder_batch(
    dev_subjects: list[int],
    decoder_name: str,
    cache_dir: Path,
    workers: int,
    torch_threads: int,
) -> None:
    t0 = time.perf_counter()
    print(f"\n--- Running {decoder_name} on {len(dev_subjects)} Dev subjects (workers={workers}, torch_threads={torch_threads}) ---", flush=True)
    if workers <= 1:
        _worker_init(torch_threads)
        for idx, sid in enumerate(dev_subjects, start=1):
            _, _, dt = _process_subject_decoder(sid, decoder_name, cache_dir)
            print(f"  [{idx}/{len(dev_subjects)}] {decoder_name} S{sid:03d} done ({dt:.1f}s, total {time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_worker_init, initargs=(torch_threads,)
        ) as pool:
            futs = {
                pool.submit(_process_subject_decoder, sid, decoder_name, cache_dir): sid
                for sid in dev_subjects
            }
            done = 0
            for fut in as_completed(futs):
                sid, _, dt = fut.result()
                done += 1
                print(
                    f"  [{done}/{len(dev_subjects)}] {decoder_name} S{sid:03d} done ({dt:.1f}s, total {time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decoders", nargs="+", default=list(DECODERS))
    parser.add_argument("--eegnet-workers", type=int, default=2)
    parser.add_argument("--eegnet-threads", type=int, default=4)
    parser.add_argument("--subjects", nargs="*", type=int, default=None)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    mne.set_log_level("WARNING")
    splits = json.loads((RESULTS_DIR / "subject_splits.json").read_text(encoding="utf-8"))
    dev_subjects: list[int] = splits["dev_subjects"]
    test_subjects: set[int] = set(splits["test_subjects"])
    assert len(set(dev_subjects) & test_subjects) == 0, "Dev/Test overlap!"

    run_subjects = args.subjects if args.subjects else dev_subjects
    assert set(run_subjects).issubset(set(dev_subjects)), "All Step C subjects must be in dev_subjects!"

    cache_dir = RESULTS_DIR / "step_c_dev_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / ".matplotlib_cache").mkdir(parents=True, exist_ok=True)

    if not args.summarize_only:
        for dec in args.decoders:
            if dec == "EEGNet":
                _run_decoder_batch(
                    run_subjects, dec, cache_dir, workers=args.eegnet_workers, torch_threads=args.eegnet_threads
                )
            else:
                _run_decoder_batch(run_subjects, dec, cache_dir, workers=1, torch_threads=4)

    # Check if all 3 decoders x all 32 dev subjects are cached before writing final summary tables
    all_cached = all(
        (cache_dir / f"S{sid:03d}__{dec.replace('+', '_')}.npz").exists()
        for sid in dev_subjects
        for dec in DECODERS
    )
    if not all_cached:
        print("\nPartial run finished (not all 32 Dev subjects x 3 decoders cached yet). Skipping final summary write.", flush=True)
        return 0

    grouped = _load_cached_outputs(dev_subjects, DECODERS, cache_dir)

    per_subj_rows: list[dict] = []
    summary_records: list[dict] = []
    global_temps: dict[str, dict[str, float]] = {}

    for dec in DECODERS:
        global_temps[dec] = {}
        for task in TASKS:
            outputs = grouped[(dec, task)]
            meta = TASK_META[task]
            n_classes = meta["n_classes"]
            chance = meta["chance"]
            u_brier = meta["uniform_brier"]

            loso_probs_map, loso_temp_map, global_t = compute_loso_dev_temperature_probs(outputs)
            global_temps[dec][task] = global_t

            pooled_y, pooled_raw_p, pooled_cal_p = [], [], []
            subj_metrics_list = []

            for out in outputs:
                sid = out.subject_id
                y = out.y_true
                raw_p = out.raw_probs
                cal_p = loso_probs_map[sid]
                in_p = out.inner_temp_probs

                preds = np.argmax(raw_p, axis=1)
                n_correct = int(np.sum(preds == y))
                n_trials = int(len(y))
                acc = float(n_correct / n_trials)
                sig, binom_p = binomial_significant(n_correct, n_trials, chance=chance, alpha=0.05)

                br_raw = multiclass_brier_score(y, raw_p, n_classes)
                br_cal = multiclass_brier_score(y, cal_p, n_classes)
                br_in = multiclass_brier_score(y, in_p, n_classes)
                row = {
                    "subject_id": sid,
                    "subject_code": f"S{sid:03d}",
                    "decoder": dec,
                    "task": task,
                    "n_trials": n_trials,
                    "n_correct": n_correct,
                    "accuracy": acc,
                    "chance": chance,
                    "binom_sig_p05": sig,
                    "binom_p_value": binom_p,
                    "brier_raw": br_raw,
                    "brier_skill_raw": _brier_skill(br_raw, u_brier),
                    "logloss_raw": multiclass_log_loss(y, raw_p),
                    "ece_raw": expected_calibration_error(y, raw_p, n_bins=10),
                    "brier_dev_loso_temp": br_cal,
                    "brier_skill_cal": _brier_skill(br_cal, u_brier),
                    "logloss_dev_loso_temp": multiclass_log_loss(y, cal_p),
                    "ece_dev_loso_temp": expected_calibration_error(y, cal_p, n_bins=10),
                    "dev_loso_temp_used": loso_temp_map[sid],
                    "brier_inner_temp": br_in,
                    "logloss_inner_temp": multiclass_log_loss(y, in_p),
                    "ece_inner_temp": expected_calibration_error(y, in_p, n_bins=10),
                }
                per_subj_rows.append(row)
                subj_metrics_list.append(row)
                pooled_y.append(y)
                pooled_raw_p.append(raw_p)
                pooled_cal_p.append(cal_p)

            sub_df = pd.DataFrame(subj_metrics_list)
            pooled_y_arr = np.concatenate(pooled_y, axis=0)
            pooled_raw_arr = np.concatenate(pooled_raw_p, axis=0)
            pooled_cal_arr = np.concatenate(pooled_cal_p, axis=0)

            summary_records.append(
                {
                    "decoder": dec,
                    "task": task,
                    "n_subjects": len(sub_df),
                    "chance": chance,
                    "uniform_brier": u_brier,
                    "n_binom_sig": int(sub_df["binom_sig_p05"].sum()),
                    "pct_binom_sig": float(100.0 * sub_df["binom_sig_p05"].mean()),
                    "global_dev_temperature": global_t,
                    "accuracy": summarize_subject_metric(sub_df["accuracy"].to_numpy(), seed=MASTER_SEED),
                    "brier_raw": summarize_subject_metric(sub_df["brier_raw"].to_numpy(), seed=MASTER_SEED),
                    "brier_skill_raw": summarize_subject_metric(sub_df["brier_skill_raw"].to_numpy(), seed=MASTER_SEED),
                    "logloss_raw": summarize_subject_metric(sub_df["logloss_raw"].to_numpy(), seed=MASTER_SEED),
                    "ece_raw": summarize_subject_metric(sub_df["ece_raw"].to_numpy(), seed=MASTER_SEED),
                    "brier_dev_loso_temp": summarize_subject_metric(
                        sub_df["brier_dev_loso_temp"].to_numpy(), seed=MASTER_SEED
                    ),
                    "brier_skill_cal": summarize_subject_metric(
                        sub_df["brier_skill_cal"].to_numpy(), seed=MASTER_SEED
                    ),
                    "logloss_dev_loso_temp": summarize_subject_metric(
                        sub_df["logloss_dev_loso_temp"].to_numpy(), seed=MASTER_SEED
                    ),
                    "ece_dev_loso_temp": summarize_subject_metric(
                        sub_df["ece_dev_loso_temp"].to_numpy(), seed=MASTER_SEED
                    ),
                    "brier_inner_temp": summarize_subject_metric(
                        sub_df["brier_inner_temp"].to_numpy(), seed=MASTER_SEED
                    ),
                    "logloss_inner_temp": summarize_subject_metric(
                        sub_df["logloss_inner_temp"].to_numpy(), seed=MASTER_SEED
                    ),
                    "ece_inner_temp": summarize_subject_metric(
                        sub_df["ece_inner_temp"].to_numpy(), seed=MASTER_SEED
                    ),
                    "pooled_ece_raw": expected_calibration_error(pooled_y_arr, pooled_raw_arr, n_bins=10),
                    "pooled_ece_dev_loso_temp": expected_calibration_error(
                        pooled_y_arr, pooled_cal_arr, n_bins=10
                    ),
                }
            )

    per_subj_df = pd.DataFrame(per_subj_rows)
    per_subj_df.to_csv(RESULTS_DIR / "step_c_dev_per_subject.csv", index=False)

    comp_rows: list[dict] = []
    decoder_pairs = [("RiemTS+LR", "CSP+LDA"), ("RiemTS+LR", "EEGNet"), ("CSP+LDA", "EEGNet")]
    metrics_to_compare = [
        "accuracy",
        "brier_dev_loso_temp",
        "logloss_dev_loso_temp",
        "ece_dev_loso_temp",
        "brier_raw",
        "logloss_raw",
        "ece_raw",
    ]
    for task in TASKS:
        tdf = per_subj_df[per_subj_df["task"] == task]
        for metric in metrics_to_compare:
            family_res = []
            for d_a, d_b in decoder_pairs:
                xa = tdf[tdf["decoder"] == d_a].sort_values("subject_id")[metric].to_numpy()
                xb = tdf[tdf["decoder"] == d_b].sort_values("subject_id")[metric].to_numpy()
                w = paired_wilcoxon_with_effects(xa, xb)
                family_res.append(
                    {
                        "task": task,
                        "metric": metric,
                        "decoder_a": d_a,
                        "decoder_b": d_b,
                        "mean_a": float(np.mean(xa)),
                        "mean_b": float(np.mean(xb)),
                        **w,
                    }
                )
            p_adj = holm_adjust([r["p_raw"] for r in family_res])
            for r, pa in zip(family_res, p_adj):
                r["p_holm"] = pa
                comp_rows.append(r)

    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "step_c_dev_comparisons.csv", index=False)

    out_summary = {
        "n_dev_subjects": len(dev_subjects),
        "dev_subjects": dev_subjects,
        "decoders": list(DECODERS),
        "tasks": list(TASKS),
        "global_dev_temperatures": global_temps,
        "summaries": summary_records,
    }
    (RESULTS_DIR / "step_c_dev_summary.json").write_text(
        json.dumps(out_summary, indent=2), encoding="utf-8"
    )

    print("\n=== Step C Summary (N_dev = 32) ===", flush=True)
    for rec in summary_records:
        acc = rec["accuracy"]
        print(
            f"{rec['decoder']:10s} | {rec['task']:9s} | "
            f"acc={acc['mean']:.3f}+/-{acc['sd']:.3f} "
            f"(CI [{acc['ci95_lo']:.3f},{acc['ci95_hi']:.3f}], sig={rec['n_binom_sig']}/{rec['n_subjects']}) | "
            f"brier_cal={rec['brier_dev_loso_temp']['mean']:.3f} | "
            f"nll_cal={rec['logloss_dev_loso_temp']['mean']:.3f} | "
            f"ece_cal={rec['ece_dev_loso_temp']['mean']:.3f} (pooled={rec['pooled_ece_dev_loso_temp']:.3f})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
