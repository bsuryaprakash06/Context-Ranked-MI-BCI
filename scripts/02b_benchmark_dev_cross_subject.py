"""Step C (Cross-Subject LOSO Regime): Evaluate cross-subject RiemTS+LR (re-centered) and EEGNet (pretrained + fine-tuned) on N_dev=32."""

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
from bci_study.cross_subject import (
    run_eegnet_group_fold,
    run_eegnet_loso_for_subject,
    run_riemann_loso_recentered,
)
from bci_study.decoders import LOROOutput, compute_loso_dev_temperature_probs
from bci_study.eeg_data import SubjectEpochs, load_subject_epochs
from bci_study.metrics import (
    binomial_significant,
    expected_calibration_error,
    holm_adjust,
    multiclass_brier_score,
    multiclass_log_loss,
    paired_wilcoxon_with_effects,
    summarize_subject_metric,
)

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


def _build_or_load_128hz_cache(dev_subjects: list[int]) -> Path:
    """Pre-load, filter (4-38 Hz), and resample Dev epochs once into data/cache."""
    from scipy.signal import resample

    cache_path = DATA_DIR.parent / "cache" / "dev_128hz_4_38.npz"
    if cache_path.exists():
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    for sid in dev_subjects:
        ep = load_subject_epochs(sid, l_freq=4.0, h_freq=38.0, data_dir=DATA_DIR)
        payload[f"S{sid:03d}__X"] = resample(ep.X, 512, axis=2).astype(np.float32)
        payload[f"S{sid:03d}__y"] = ep.y
        payload[f"S{sid:03d}__runs"] = ep.runs
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(cache_path)
    return cache_path


def _eegnet_worker_subject(
    dev_subjects: list[int],
    target_sid: int,
    tasks: tuple[str, ...],
    cache_dir: Path,
    resampled_cache_path: Path,
) -> tuple[int, float]:
    cache_file = cache_dir / f"S{target_sid:03d}__EEGNet_Cross.npz"
    if cache_file.exists():
        return target_sid, 0.0

    t0 = time.perf_counter()
    raw_cache = np.load(resampled_cache_path)
    eps4: dict[int, SubjectEpochs] = {
        sid: SubjectEpochs(
            subject_id=sid,
            X=raw_cache[f"S{sid:03d}__X"],
            y=raw_cache[f"S{sid:03d}__y"],
            runs=raw_cache[f"S{sid:03d}__runs"],
            sfreq=128.0,
            ch_names=[],
        )
        for sid in dev_subjects
    }
    payload: dict[str, np.ndarray] = {}
    for task in tasks:
        zs_out, ft_out, _ = run_eegnet_loso_for_subject(
            eps4,
            target_sid=target_sid,
            task=task,
            pretrain_epochs=15,
            finetune_epochs=20,
            pretrain_batch_size=256,
            seed=MASTER_SEED,
        )
        for prefix, out in [("zs", zs_out), ("ft", ft_out)]:
            payload[f"{task}__{prefix}__y_true"] = out.y_true
            payload[f"{task}__{prefix}__runs"] = out.runs
            payload[f"{task}__{prefix}__raw_logits"] = out.raw_logits
            payload[f"{task}__{prefix}__raw_probs"] = out.raw_probs

    tmp_file = cache_dir / f"S{target_sid:03d}__EEGNet_Cross.tmp.npz"
    np.savez(tmp_file, **payload)
    tmp_file.replace(cache_file)
    return target_sid, time.perf_counter() - t0


def _summarize_model(
    decoder_label: str,
    task: str,
    outputs: list[LOROOutput],
    per_subj_rows: list[dict],
) -> dict:
    meta = TASK_META[task]
    n_classes = meta["n_classes"]
    chance = meta["chance"]
    u_brier = meta["uniform_brier"]

    loso_probs_map, loso_temp_map, global_t = compute_loso_dev_temperature_probs(outputs)
    pooled_y, pooled_raw_p, pooled_cal_p = [], [], []
    rows_local = []

    for out in outputs:
        sid = out.subject_id
        y = out.y_true
        raw_p = out.raw_probs
        cal_p = loso_probs_map[sid]
        n_correct = int(np.sum(np.argmax(raw_p, axis=1) == y))
        n_trials = int(len(y))
        acc = float(n_correct / n_trials)
        sig, binom_p = binomial_significant(n_correct, n_trials, chance=chance, alpha=0.05)

        br_raw = multiclass_brier_score(y, raw_p, n_classes)
        br_cal = multiclass_brier_score(y, cal_p, n_classes)
        row = {
            "subject_id": sid,
            "subject_code": f"S{sid:03d}",
            "decoder": decoder_label,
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
        }
        per_subj_rows.append(row)
        rows_local.append(row)
        pooled_y.append(y)
        pooled_raw_p.append(raw_p)
        pooled_cal_p.append(cal_p)

    sub_df = pd.DataFrame(rows_local)
    return {
        "decoder": decoder_label,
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
        "brier_dev_loso_temp": summarize_subject_metric(sub_df["brier_dev_loso_temp"].to_numpy(), seed=MASTER_SEED),
        "brier_skill_cal": summarize_subject_metric(sub_df["brier_skill_cal"].to_numpy(), seed=MASTER_SEED),
        "logloss_dev_loso_temp": summarize_subject_metric(sub_df["logloss_dev_loso_temp"].to_numpy(), seed=MASTER_SEED),
        "ece_dev_loso_temp": summarize_subject_metric(sub_df["ece_dev_loso_temp"].to_numpy(), seed=MASTER_SEED),
        "pooled_ece_raw": expected_calibration_error(
            np.concatenate(pooled_y), np.concatenate(pooled_raw_p), n_bins=10
        ),
        "pooled_ece_dev_loso_temp": expected_calibration_error(
            np.concatenate(pooled_y), np.concatenate(pooled_cal_p), n_bins=10
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-riemann", action="store_true")
    parser.add_argument("--skip-eegnet", action="store_true")
    parser.add_argument("--eegnet-workers", type=int, default=1)
    parser.add_argument("--eegnet-threads", type=int, default=8)
    parser.add_argument("--eegnet-group-folds", type=int, default=8)
    parser.add_argument("--subjects", nargs="*", type=int, default=None)
    args = parser.parse_args()

    mne.set_log_level("WARNING")
    splits = json.loads((RESULTS_DIR / "subject_splits.json").read_text(encoding="utf-8"))
    dev_subjects: list[int] = splits["dev_subjects"]
    test_subjects: set[int] = set(splits["test_subjects"])
    assert len(set(dev_subjects) & test_subjects) == 0

    run_subjects = args.subjects if args.subjects else dev_subjects
    assert set(run_subjects).issubset(set(dev_subjects))

    cache_dir = RESULTS_DIR / "step_c_dev_cross_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / ".matplotlib_cache").mkdir(parents=True, exist_ok=True)

    # 1. RiemTS+LR with Riemannian re-centering (zero-label and 50/50 calibrated)
    riem_cache = cache_dir / "riemann_loso_all_dev.npz"
    if not args.skip_riemann and not riem_cache.exists():
        print(f"Running cross-subject LOSO RiemTS+LR (re-centered) on N_dev={len(dev_subjects)}...", flush=True)
        t0 = time.perf_counter()
        eps8 = {sid: load_subject_epochs(sid, 8.0, 30.0, data_dir=DATA_DIR) for sid in dev_subjects}
        payload: dict[str, np.ndarray] = {}
        for task in TASKS:
            z_outs, c_outs = run_riemann_loso_recentered(eps8, dev_subjects, task=task, c_reg=0.05, seed=MASTER_SEED)
            for tag, outs in [("zero", z_outs), ("cal", c_outs)]:
                for out in outs:
                    p = f"S{out.subject_id:03d}__{task}__{tag}"
                    payload[f"{p}__y_true"] = out.y_true
                    payload[f"{p}__runs"] = out.runs
                    payload[f"{p}__raw_logits"] = out.raw_logits
                    payload[f"{p}__raw_probs"] = out.raw_probs
        tmp = cache_dir / "riemann_loso_all_dev.tmp.npz"
        np.savez(tmp, **payload)
        tmp.replace(riem_cache)
        print(f"RiemTS+LR cross-subject LOSO done in {time.perf_counter()-t0:.1f}s.", flush=True)

    # 2. EEGNet pretrained on disjoint Dev subjects, then fine-tuned per target subject
    eeg_suffix = f"EEGNet_CrossK{args.eegnet_group_folds}" if args.eegnet_group_folds > 0 else "EEGNet_Cross"
    if not args.skip_eegnet:
        t0 = time.perf_counter()
        resampled_cache_path = _build_or_load_128hz_cache(dev_subjects)
        if args.eegnet_group_folds > 0:
            _worker_init(args.eegnet_threads)
            raw_cache = np.load(resampled_cache_path)
            eps4: dict[int, SubjectEpochs] = {
                sid: SubjectEpochs(
                    subject_id=sid,
                    X=raw_cache[f"S{sid:03d}__X"],
                    y=raw_cache[f"S{sid:03d}__y"],
                    runs=raw_cache[f"S{sid:03d}__runs"],
                    sfreq=128.0,
                    ch_names=[],
                )
                for sid in dev_subjects
            }
            k_folds = int(args.eegnet_group_folds)
            folds = [list(arr.tolist()) for arr in np.array_split(dev_subjects, k_folds)]
            print(
                f"Running {k_folds}-fold group cross-subject EEGNet on N_dev={len(dev_subjects)} "
                f"(threads={args.eegnet_threads})...",
                flush=True,
            )
            for f_idx, target_ids in enumerate(folds):
                pending = [sid for sid in target_ids if not (cache_dir / f"S{sid:03d}__{eeg_suffix}.npz").exists()]
                if not pending:
                    print(f"  [fold {f_idx+1}/{k_folds}] cached ({target_ids})", flush=True)
                    continue
                payload_map: dict[int, dict[str, np.ndarray]] = {sid: {} for sid in pending}
                ft0 = time.perf_counter()
                for task in TASKS:
                    t_tsk = time.perf_counter()
                    out_map, _ = run_eegnet_group_fold(
                        eps4,
                        target_ids=pending,
                        fold_idx=f_idx,
                        task=task,
                        pretrain_epochs=15,
                        finetune_epochs=20,
                        pretrain_batch_size=256,
                        seed=MASTER_SEED,
                    )
                    for sid, (zs_out, ft_out) in out_map.items():
                        for prefix, out in [("zs", zs_out), ("ft", ft_out)]:
                            payload_map[sid][f"{task}__{prefix}__y_true"] = out.y_true
                            payload_map[sid][f"{task}__{prefix}__runs"] = out.runs
                            payload_map[sid][f"{task}__{prefix}__raw_logits"] = out.raw_logits
                            payload_map[sid][f"{task}__{prefix}__raw_probs"] = out.raw_probs
                    print(
                        f"    fold {f_idx+1}/{k_folds} task={task} done in {time.perf_counter()-t_tsk:.1f}s",
                        flush=True,
                    )
                for sid in pending:
                    cf = cache_dir / f"S{sid:03d}__{eeg_suffix}.npz"
                    tf = cache_dir / f"S{sid:03d}__{eeg_suffix}.tmp.npz"
                    np.savez(tf, **payload_map[sid])
                    tf.replace(cf)
                print(
                    f"  [fold {f_idx+1}/{k_folds}] targets={pending} done in {time.perf_counter()-ft0:.1f}s "
                    f"(total {time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        else:
            print(
                f"Running cross-subject LOSO EEGNet (pretrain+finetune) on {len(run_subjects)} Dev subjects "
                f"(workers={args.eegnet_workers}, threads={args.eegnet_threads})...",
                flush=True,
            )
            if args.eegnet_workers <= 1:
                _worker_init(args.eegnet_threads)
                for idx, sid in enumerate(run_subjects, start=1):
                    _, dt = _eegnet_worker_subject(dev_subjects, sid, TASKS, cache_dir, resampled_cache_path)
                    print(f"  [{idx}/{len(run_subjects)}] EEGNet_Cross S{sid:03d} done ({dt:.1f}s, total {time.perf_counter()-t0:.1f}s)", flush=True)
            else:
                with ProcessPoolExecutor(
                    max_workers=args.eegnet_workers, initializer=_worker_init, initargs=(args.eegnet_threads,)
                ) as pool:
                    futs = {
                        pool.submit(_eegnet_worker_subject, dev_subjects, sid, TASKS, cache_dir, resampled_cache_path): sid
                        for sid in run_subjects
                    }
                    done = 0
                    for fut in as_completed(futs):
                        sid, dt = fut.result()
                        done += 1
                        print(
                            f"  [{done}/{len(run_subjects)}] EEGNet_Cross S{sid:03d} done ({dt:.1f}s, total {time.perf_counter()-t0:.1f}s)",
                            flush=True,
                        )

    # Check completeness before summarizing
    all_eegnet_done = all((cache_dir / f"S{sid:03d}__{eeg_suffix}.npz").exists() for sid in dev_subjects)
    if not (riem_cache.exists() and all_eegnet_done):
        print("Partial cross-subject run finished; waiting for remaining subjects before summary.", flush=True)
        return 0

    riem_data = np.load(riem_cache)
    grouped: dict[tuple[str, str], list[LOROOutput]] = {}
    for model_name in ("RiemTS+LR_CrossRecenter", "RiemTS+LR_CrossCal", "EEGNet_CrossZeroShot", "EEGNet_CrossFinetuned"):
        for task in TASKS:
            grouped[(model_name, task)] = []

    for sid in dev_subjects:
        eeg_data = np.load(cache_dir / f"S{sid:03d}__{eeg_suffix}.npz")
        for task in TASKS:
            for tag, name in [("zero", "RiemTS+LR_CrossRecenter"), ("cal", "RiemTS+LR_CrossCal")]:
                p = f"S{sid:03d}__{task}__{tag}"
                grouped[(name, task)].append(
                    LOROOutput(sid, name, task, riem_data[f"{p}__y_true"], riem_data[f"{p}__runs"], riem_data[f"{p}__raw_logits"], riem_data[f"{p}__raw_probs"], riem_data[f"{p}__raw_probs"], [1.0, 1.0, 1.0])
                )
            for tag, name in [("zs", "EEGNet_CrossZeroShot"), ("ft", "EEGNet_CrossFinetuned")]:
                p = f"{task}__{tag}"
                grouped[(name, task)].append(
                    LOROOutput(sid, name, task, eeg_data[f"{p}__y_true"], eeg_data[f"{p}__runs"], eeg_data[f"{p}__raw_logits"], eeg_data[f"{p}__raw_probs"], eeg_data[f"{p}__raw_probs"], [1.0, 1.0, 1.0])
                )

    per_subj_rows: list[dict] = []
    summaries: list[dict] = []
    for (name, task), outs in grouped.items():
        summaries.append(_summarize_model(name, task, outs, per_subj_rows))

    per_df = pd.DataFrame(per_subj_rows)
    per_df.to_csv(RESULTS_DIR / "step_c_dev_cross_per_subject.csv", index=False)

    # Compare Cross-Subject winners against Within-Subject RiemTS+LR (from step_c_dev_per_subject.csv)
    within_df = pd.read_csv(RESULTS_DIR / "step_c_dev_per_subject.csv")
    within_riem = within_df[within_df["decoder"] == "RiemTS+LR"].copy()
    within_riem["decoder"] = "RiemTS+LR_WithinLORO"
    combined_df = pd.concat([within_riem, per_df], ignore_index=True)

    comp_rows: list[dict] = []
    pairs = [
        ("RiemTS+LR_WithinLORO", "RiemTS+LR_CrossRecenter"),
        ("RiemTS+LR_WithinLORO", "RiemTS+LR_CrossCal"),
        ("RiemTS+LR_WithinLORO", "EEGNet_CrossFinetuned"),
        ("RiemTS+LR_CrossCal", "EEGNet_CrossFinetuned"),
    ]
    for task in TASKS:
        tdf = combined_df[combined_df["task"] == task]
        for metric in ("accuracy", "brier_dev_loso_temp", "logloss_dev_loso_temp"):
            fam = []
            for a, b in pairs:
                xa = tdf[tdf["decoder"] == a].sort_values("subject_id")[metric].to_numpy()
                xb = tdf[tdf["decoder"] == b].sort_values("subject_id")[metric].to_numpy()
                w = paired_wilcoxon_with_effects(xa, xb)
                fam.append({"task": task, "metric": metric, "decoder_a": a, "decoder_b": b, "mean_a": float(np.mean(xa)), "mean_b": float(np.mean(xb)), **w})
            for r, pa in zip(fam, holm_adjust([x["p_raw"] for x in fam])):
                r["p_holm"] = pa
                comp_rows.append(r)

    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "step_c_dev_cross_comparisons.csv", index=False)
    (RESULTS_DIR / "step_c_dev_cross_summary.json").write_text(
        json.dumps(
            {
                "n_dev_subjects": len(dev_subjects),
                "eegnet_cross_protocol": (
                    f"{args.eegnet_group_folds}-fold Leave-Group-Out (pretrain on ~28 Dev, fine-tune per target cal_idx)"
                    if args.eegnet_group_folds > 0
                    else "32-fold Leave-One-Subject-Out (pretrain on 31 Dev, fine-tune per target cal_idx)"
                ),
                "riemann_cross_protocol": "32-fold Leave-One-Subject-Out (Riemannian re-centering on cal_idx)",
                "summaries": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Step C Cross-Subject Summary (N_dev = 32) ===", flush=True)
    for rec in summaries:
        acc = rec["accuracy"]
        print(
            f"{rec['decoder']:24s} | {rec['task']:9s} | acc={acc['mean']:.3f}+/-{acc['sd']:.3f} "
            f"(CI [{acc['ci95_lo']:.3f},{acc['ci95_hi']:.3f}], sig={rec['n_binom_sig']}/32) | "
            f"brier_cal={rec['brier_dev_loso_temp']['mean']:.3f} (skill={rec['brier_skill_cal']['mean']:.3f}) | "
            f"nll_cal={rec['logloss_dev_loso_temp']['mean']:.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
