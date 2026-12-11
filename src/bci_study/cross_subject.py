"""Cross-subject LOSO decoders with Riemannian re-centering and EEGNet fine-tuning."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from braindecode.models import EEGNet
from pyriemann.estimation import Covariances
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.mean import mean_riemann
from pyriemann.geometry.tangentspace import tangent_space
from scipy.signal import resample
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from bci_study.config import IMAGERY_RUNS_FF, IMAGERY_RUNS_LR, MASTER_SEED
from bci_study.decoders import LOROOutput
from bci_study.eeg_data import (
    SubjectEpochs,
    get_binary_loro_splits,
    get_four_class_loro_splits,
)
from bci_study.metrics import apply_temperature, probs_to_logits


def _extract_task_arrays(
    subj: SubjectEpochs,
    task: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]], int]:
    """Slice subject epochs and LORO folds for '4class', 'lr_2class', or 'ff_2class'."""
    if task == "4class":
        idx = np.arange(len(subj.y))
        y = subj.y.copy()
        runs = subj.runs.copy()
        splits = get_four_class_loro_splits(runs)
        n_classes = 4
    elif task == "lr_2class":
        idx = np.flatnonzero(np.isin(subj.runs, IMAGERY_RUNS_LR))
        y = subj.y[idx].copy()
        runs = subj.runs[idx].copy()
        splits = get_binary_loro_splits(runs, IMAGERY_RUNS_LR)
        n_classes = 2
    elif task == "ff_2class":
        idx = np.flatnonzero(np.isin(subj.runs, IMAGERY_RUNS_FF))
        y = (subj.y[idx] - 2).astype(np.int64)
        runs = subj.runs[idx].copy()
        splits = get_binary_loro_splits(runs, IMAGERY_RUNS_FF)
        n_classes = 2
    else:
        raise ValueError(f"Unknown task: {task}")
    return subj.X[idx], y, runs, splits, n_classes


def run_riemann_loso_recentered(
    subjects_epochs: dict[int, SubjectEpochs],
    target_ids: list[int],
    task: str = "4class",
    c_reg: float = 0.05,
    seed: int = MASTER_SEED,
) -> tuple[list[LOROOutput], list[LOROOutput]]:
    """Run LOSO RiemTS+LR with Riemannian re-centering (both zero-label and 50/50 calibrated)."""
    all_ids = sorted(subjects_epochs.keys())
    cov_est = Covariances(estimator="oas")

    cov_map: dict[int, np.ndarray] = {}
    y_map: dict[int, np.ndarray] = {}
    runs_map: dict[int, np.ndarray] = {}
    splits_map: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    src_tang_map: dict[int, np.ndarray] = {}
    n_classes = 4

    for sid in all_ids:
        X_t, y_t, r_t, sp_t, n_classes = _extract_task_arrays(subjects_epochs[sid], task)
        C = cov_est.transform(X_t * 1e6)
        cov_map[sid] = C
        y_map[sid] = y_t
        runs_map[sid] = r_t
        splits_map[sid] = sp_t
        M_src = mean_riemann(C)
        W_src = invsqrtm(M_src)
        src_tang_map[sid] = tangent_space(W_src @ C @ W_src, np.eye(C.shape[1]), metric="riemann")

    zero_outputs: list[LOROOutput] = []
    cal_outputs: list[LOROOutput] = []

    for target_sid in target_ids:
        Z_src = np.concatenate([src_tang_map[j] for j in all_ids if j != target_sid], axis=0)
        y_src = np.concatenate([y_map[j] for j in all_ids if j != target_sid], axis=0)
        scaler = StandardScaler().fit(Z_src)
        clf_src = LogisticRegression(C=c_reg, max_iter=2000, random_state=seed)
        clf_src.fit(scaler.transform(Z_src), y_src)

        C_tgt = cov_map[target_sid]
        y_tgt = y_map[target_sid]
        runs_tgt = runs_map[target_sid]
        n_trials = len(y_tgt)

        logits_zero = np.zeros((n_trials, n_classes), dtype=np.float64)
        logits_cal = np.zeros((n_trials, n_classes), dtype=np.float64)

        for fold_idx, (cal_idx, eval_idx) in enumerate(splits_map[target_sid]):
            assert len(set(runs_tgt[cal_idx]) & set(runs_tgt[eval_idx])) == 0
            # Estimate target Riemannian mean strictly on disjoint calibration runs
            M_cal = mean_riemann(C_tgt[cal_idx])
            W_cal = invsqrtm(M_cal)
            Z_cal = scaler.transform(
                tangent_space(W_cal @ C_tgt[cal_idx] @ W_cal, np.eye(C_tgt.shape[1]), metric="riemann")
            )
            Z_eval = scaler.transform(
                tangent_space(W_cal @ C_tgt[eval_idx] @ W_cal, np.eye(C_tgt.shape[1]), metric="riemann")
            )

            p_src = clf_src.predict_proba(Z_eval)
            l_src = probs_to_logits(p_src)
            logits_zero[eval_idx] = l_src

            # Supervised per-subject calibration LR fitted strictly on cal_idx
            clf_sub = LogisticRegression(C=c_reg, max_iter=2000, random_state=seed + fold_idx)
            clf_sub.fit(Z_cal, y_tgt[cal_idx])
            p_sub = clf_sub.predict_proba(Z_eval)
            p_blend = 0.5 * p_src + 0.5 * p_sub
            logits_cal[eval_idx] = probs_to_logits(p_blend)

        zero_outputs.append(
            LOROOutput(
                subject_id=target_sid,
                decoder_name="RiemTS+LR_CrossRecenter",
                task=task,
                y_true=y_tgt,
                runs=runs_tgt,
                raw_logits=logits_zero,
                raw_probs=apply_temperature(logits_zero, 1.0),
                inner_temp_probs=apply_temperature(logits_zero, 1.0),
                inner_temperatures=[1.0, 1.0, 1.0],
            )
        )
        cal_outputs.append(
            LOROOutput(
                subject_id=target_sid,
                decoder_name="RiemTS+LR_CrossCal",
                task=task,
                y_true=y_tgt,
                runs=runs_tgt,
                raw_logits=logits_cal,
                raw_probs=apply_temperature(logits_cal, 1.0),
                inner_temp_probs=apply_temperature(logits_cal, 1.0),
                inner_temperatures=[1.0, 1.0, 1.0],
            )
        )

    return zero_outputs, cal_outputs


def _run_eegnet_pretrain_and_targets(
    subjects_epochs: dict[int, SubjectEpochs],
    src_ids: list[int],
    target_ids: list[int],
    task: str = "4class",
    pretrain_epochs: int = 15,
    finetune_epochs: int = 20,
    pretrain_batch_size: int = 256,
    pretrain_lr: float = 3e-3,
    finetune_lr: float = 1e-3,
    seed: int = MASTER_SEED,
    fold_tag: int = 0,
) -> dict[int, tuple[LOROOutput, LOROOutput]]:
    """Shared helper: pretrain EEGNet on src_ids and evaluate zero-shot + fine-tuned on target_ids."""
    X_src_list: list[np.ndarray] = []
    y_src_list: list[np.ndarray] = []
    n_classes = 4
    for sid in src_ids:
        X_t, y_t, _, _, n_classes = _extract_task_arrays(subjects_epochs[sid], task)
        X_res = X_t if X_t.shape[2] == 512 else resample(X_t, 512, axis=2)
        mu = X_res.mean(axis=(0, 2), keepdims=True)
        sd = np.maximum(X_res.std(axis=(0, 2), keepdims=True), 1e-12)
        X_src_list.append(((X_res - mu) / sd).astype(np.float32))
        y_src_list.append(y_t)

    X_src = np.concatenate(X_src_list, axis=0)
    y_src = np.concatenate(y_src_list, axis=0)

    fold_seed = seed + fold_tag
    torch.manual_seed(fold_seed)
    np.random.seed(fold_seed)

    base_model = EEGNet(
        n_chans=X_src.shape[1],
        n_outputs=n_classes,
        n_times=512,
        sfreq=128.0,
        F1=8,
        D=2,
        F2=16,
        kernel_length=64,
        drop_prob=0.5,
        batch_norm_momentum=0.1,
        final_layer_with_constraint=True,
    )
    base_model.to(torch.device("cpu"))

    gen = torch.Generator()
    gen.manual_seed(fold_seed)
    dl_pre = DataLoader(
        TensorDataset(torch.from_numpy(X_src), torch.from_numpy(y_src)),
        batch_size=min(pretrain_batch_size, len(y_src)),
        shuffle=True,
        generator=gen,
    )
    opt_pre = torch.optim.AdamW(base_model.parameters(), lr=pretrain_lr, weight_decay=1e-2)
    sched_pre = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pre, T_max=pretrain_epochs)
    crit = nn.CrossEntropyLoss()

    base_model.train()
    for _ in range(pretrain_epochs):
        for xb, yb in dl_pre:
            opt_pre.zero_grad()
            loss = crit(base_model(xb), yb)
            loss.backward()
            opt_pre.step()
        sched_pre.step()

    out_map: dict[int, tuple[LOROOutput, LOROOutput]] = {}
    for target_sid in target_ids:
        X_tgt_raw, y_tgt, runs_tgt, splits_tgt, _ = _extract_task_arrays(subjects_epochs[target_sid], task)
        X_tgt_128 = X_tgt_raw if X_tgt_raw.shape[2] == 512 else resample(X_tgt_raw, 512, axis=2)

        zs_logits = np.zeros((len(y_tgt), n_classes), dtype=np.float64)
        ft_logits = np.zeros((len(y_tgt), n_classes), dtype=np.float64)
        tgt_seed = seed + target_sid

        for f_idx, (cal_idx, eval_idx) in enumerate(splits_tgt):
            assert len(set(runs_tgt[cal_idx]) & set(runs_tgt[eval_idx])) == 0
            # Standardize strictly using calibration fold statistics
            mu_cal = X_tgt_128[cal_idx].mean(axis=(0, 2), keepdims=True)
            sd_cal = np.maximum(X_tgt_128[cal_idx].std(axis=(0, 2), keepdims=True), 1e-12)
            X_cal = ((X_tgt_128[cal_idx] - mu_cal) / sd_cal).astype(np.float32)
            X_eval = ((X_tgt_128[eval_idx] - mu_cal) / sd_cal).astype(np.float32)

            base_model.eval()
            with torch.no_grad():
                zs_logits[eval_idx] = base_model(torch.from_numpy(X_eval)).cpu().numpy()

            torch.manual_seed(tgt_seed * 10 + f_idx)
            ft_model = copy.deepcopy(base_model)
            gen_ft = torch.Generator()
            gen_ft.manual_seed(tgt_seed * 10 + f_idx)
            dl_ft = DataLoader(
                TensorDataset(torch.from_numpy(X_cal), torch.from_numpy(y_tgt[cal_idx])),
                batch_size=min(30, len(cal_idx)),
                shuffle=True,
                generator=gen_ft,
            )
            opt_ft = torch.optim.AdamW(ft_model.parameters(), lr=finetune_lr, weight_decay=1e-2)
            sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=finetune_epochs)
            ft_model.train()
            for _ in range(finetune_epochs):
                for xb, yb in dl_ft:
                    opt_ft.zero_grad()
                    loss = crit(ft_model(xb), yb)
                    loss.backward()
                    opt_ft.step()
                sched_ft.step()

            ft_model.eval()
            with torch.no_grad():
                ft_logits[eval_idx] = ft_model(torch.from_numpy(X_eval)).cpu().numpy()

        zs_out = LOROOutput(
            subject_id=target_sid,
            decoder_name="EEGNet_CrossZeroShot",
            task=task,
            y_true=y_tgt,
            runs=runs_tgt,
            raw_logits=zs_logits,
            raw_probs=apply_temperature(zs_logits, 1.0),
            inner_temp_probs=apply_temperature(zs_logits, 1.0),
            inner_temperatures=[1.0, 1.0, 1.0],
        )
        ft_out = LOROOutput(
            subject_id=target_sid,
            decoder_name="EEGNet_CrossFinetuned",
            task=task,
            y_true=y_tgt,
            runs=runs_tgt,
            raw_logits=ft_logits,
            raw_probs=apply_temperature(ft_logits, 1.0),
            inner_temp_probs=apply_temperature(ft_logits, 1.0),
            inner_temperatures=[1.0, 1.0, 1.0],
        )
        out_map[target_sid] = (zs_out, ft_out)
    return out_map


def run_eegnet_loso_for_subject(
    subjects_epochs: dict[int, SubjectEpochs],
    target_sid: int,
    task: str = "4class",
    pretrain_epochs: int = 15,
    finetune_epochs: int = 20,
    pretrain_batch_size: int = 256,
    pretrain_lr: float = 3e-3,
    finetune_lr: float = 1e-3,
    seed: int = MASTER_SEED,
) -> tuple[LOROOutput, LOROOutput, float]:
    """Pretrain EEGNet on all other subjects in subjects_epochs, then fine-tune per LORO fold."""
    t0 = time.perf_counter()
    all_ids = sorted(subjects_epochs.keys())
    src_ids = [sid for sid in all_ids if sid != target_sid]
    out_map = _run_eegnet_pretrain_and_targets(
        subjects_epochs=subjects_epochs,
        src_ids=src_ids,
        target_ids=[target_sid],
        task=task,
        pretrain_epochs=pretrain_epochs,
        finetune_epochs=finetune_epochs,
        pretrain_batch_size=pretrain_batch_size,
        pretrain_lr=pretrain_lr,
        finetune_lr=finetune_lr,
        seed=seed,
        fold_tag=target_sid,
    )
    zs_out, ft_out = out_map[target_sid]
    return zs_out, ft_out, time.perf_counter() - t0


def run_eegnet_group_fold(
    subjects_epochs: dict[int, SubjectEpochs],
    target_ids: list[int],
    fold_idx: int,
    task: str = "4class",
    pretrain_epochs: int = 15,
    finetune_epochs: int = 20,
    pretrain_batch_size: int = 256,
    pretrain_lr: float = 3e-3,
    finetune_lr: float = 1e-3,
    seed: int = MASTER_SEED,
) -> tuple[dict[int, tuple[LOROOutput, LOROOutput]], float]:
    """Pretrain EEGNet on all subjects outside target_ids, then fine-tune per target subject."""
    t0 = time.perf_counter()
    target_set = set(target_ids)
    src_ids = [sid for sid in sorted(subjects_epochs.keys()) if sid not in target_set]
    assert len(set(src_ids) & target_set) == 0
    out_map = _run_eegnet_pretrain_and_targets(
        subjects_epochs=subjects_epochs,
        src_ids=src_ids,
        target_ids=target_ids,
        task=task,
        pretrain_epochs=pretrain_epochs,
        finetune_epochs=finetune_epochs,
        pretrain_batch_size=pretrain_batch_size,
        pretrain_lr=pretrain_lr,
        finetune_lr=finetune_lr,
        seed=seed,
        fold_tag=100 + fold_idx,
    )
    return out_map, time.perf_counter() - t0
