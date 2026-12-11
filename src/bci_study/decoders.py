"""MI decoders (CSP+LDA, Riemannian TS+LR, EEGNet) with strict LORO CV and disjoint calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from braindecode.models import EEGNet
from mne.decoding import CSP
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import resample
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from bci_study.config import IMAGERY_RUNS_FF, IMAGERY_RUNS_LR, MASTER_SEED
from bci_study.eeg_data import (
    SubjectEpochs,
    get_binary_loro_splits,
    get_four_class_loro_splits,
)
from bci_study.metrics import apply_temperature, fit_temperature, probs_to_logits


def _set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _fit_predict_csp_lda(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_components: int,
) -> np.ndarray:
    """Fit CSP+LDA on training trials and return log-probability logits on test trials."""
    csp = CSP(
        n_components=n_components,
        reg="ledoit_wolf",
        log=True,
        cov_est="epoch",
        transform_into="average_power",
    )
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    pipe = make_pipeline(csp, lda)
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)
    return probs_to_logits(probs)


def _fit_predict_riemann_ts_lr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    c_reg: float = 0.05,
    seed: int = MASTER_SEED,
) -> np.ndarray:
    """Fit OAS covariance + Riemannian TangentSpace + LogisticRegression and return logits."""
    # Scale Volts -> uV so covariance entries are numerically well-scaled (~O(1..100))
    X_tr = X_train * 1e6
    X_te = X_test * 1e6
    cov = Covariances(estimator="oas")
    ts = TangentSpace(metric="riemann")
    scaler = StandardScaler()
    clf = LogisticRegression(C=c_reg, max_iter=2000, random_state=seed)
    pipe = make_pipeline(cov, ts, scaler, clf)
    pipe.fit(X_tr, y_train)
    probs = pipe.predict_proba(X_te)
    return probs_to_logits(probs)


def _fit_predict_eegnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    max_epochs: int = 60,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    drop_prob: float = 0.5,
    batch_size: int = 30,
    batch_norm_momentum: float = 0.1,
    target_sfreq: float = 128.0,
    target_n_times: int = 512,
    seed: int = MASTER_SEED,
) -> np.ndarray:
    """Fit deterministic canonical 128 Hz EEGNet on training trials (train-fold standardized)."""
    _set_torch_seed(seed)

    # Resample 4.0s windows to 128 Hz (512 samples) matching EEGNet's kernel_length=64 design
    X_tr_res = resample(X_train, target_n_times, axis=2)
    X_te_res = resample(X_test, target_n_times, axis=2)

    # Channel-wise mean and std computed strictly on training trials
    mu = X_tr_res.mean(axis=(0, 2), keepdims=True)
    sd = X_tr_res.std(axis=(0, 2), keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)

    X_tr = ((X_tr_res - mu) / sd).astype(np.float32)
    X_te = ((X_te_res - mu) / sd).astype(np.float32)

    classes = np.sort(np.unique(y_train))
    y_tr = np.searchsorted(classes, y_train).astype(np.int64)

    n_chans = X_tr.shape[1]
    model = EEGNet(
        n_chans=n_chans,
        n_outputs=n_classes,
        n_times=target_n_times,
        sfreq=target_sfreq,
        F1=8,
        D=2,
        F2=16,
        kernel_length=64,
        drop_prob=drop_prob,
        batch_norm_momentum=batch_norm_momentum,
        final_layer_with_constraint=True,
    )
    model.to(torch.device("cpu"))

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(ds, batch_size=min(batch_size, len(y_tr)), shuffle=True, generator=gen)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(max_epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        test_logits = model(torch.from_numpy(X_te)).cpu().numpy()
    return test_logits.astype(np.float64)


def _fit_predict_decoder(
    decoder_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    seed: int,
    csp_n_components: int = 8,
    riem_c: float = 0.05,
    eegnet_epochs: int = 60,
) -> np.ndarray:
    """Dispatch training + logit prediction for one decoder on one split."""
    if decoder_name == "CSP+LDA":
        return _fit_predict_csp_lda(
            X_train, y_train, X_test, n_components=csp_n_components
        )
    if decoder_name == "RiemTS+LR":
        return _fit_predict_riemann_ts_lr(
            X_train, y_train, X_test, c_reg=riem_c, seed=seed
        )
    if decoder_name == "EEGNet":
        return _fit_predict_eegnet(
            X_train,
            y_train,
            X_test,
            n_classes=n_classes,
            max_epochs=eegnet_epochs,
            seed=seed,
        )
    raise ValueError(f"Unknown decoder: {decoder_name}")


def _inner_loro_splits(
    runs_subset: np.ndarray,
    is_four_class: bool,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create run-disjoint inner 2-fold LORO splits inside an outer training set."""
    unique_runs = sorted(np.unique(runs_subset).tolist())
    if not is_four_class:
        assert len(unique_runs) == 2, f"Expected 2 inner runs, got {unique_runs}"
        return [
            (np.flatnonzero(runs_subset == unique_runs[0]), np.flatnonzero(runs_subset == unique_runs[1])),
            (np.flatnonzero(runs_subset == unique_runs[1]), np.flatnonzero(runs_subset == unique_runs[0])),
        ]
    lr_runs = [r for r in unique_runs if r in IMAGERY_RUNS_LR]
    ff_runs = [r for r in unique_runs if r in IMAGERY_RUNS_FF]
    assert len(lr_runs) == 2 and len(ff_runs) == 2, f"Unexpected inner 4-class runs: {unique_runs}"
    pair_a = [lr_runs[0], ff_runs[0]]
    pair_b = [lr_runs[1], ff_runs[1]]
    mask_a = np.isin(runs_subset, pair_a)
    mask_b = np.isin(runs_subset, pair_b)
    return [
        (np.flatnonzero(mask_a), np.flatnonzero(mask_b)),
        (np.flatnonzero(mask_b), np.flatnonzero(mask_a)),
    ]


@dataclass
class LOROOutput:
    """Out-of-fold predictions and raw/calibrated probabilities for one subject & task."""

    subject_id: int
    decoder_name: str
    task: str
    y_true: np.ndarray
    runs: np.ndarray
    raw_logits: np.ndarray
    raw_probs: np.ndarray
    inner_temp_probs: np.ndarray
    inner_temperatures: list[float]


def run_subject_loro(
    subj: SubjectEpochs,
    decoder_name: str,
    task: str = "4class",
    seed: int = MASTER_SEED,
    csp_n_components: int = 8,
    riem_c: float = 0.05,
    eegnet_epochs: int = 60,
    fit_inner_temp: bool = False,
) -> LOROOutput:
    """Run strict leave-one-run-out CV for one subject on '4class', 'lr_2class', or 'ff_2class'."""
    if task == "4class":
        idx_sub = np.arange(len(subj.y))
        y_task = subj.y.copy()
        runs_task = subj.runs.copy()
        splits = get_four_class_loro_splits(runs_task)
        n_classes = 4
        is_four_class = True
        n_comp = csp_n_components
    elif task == "lr_2class":
        idx_sub = np.flatnonzero(np.isin(subj.runs, IMAGERY_RUNS_LR))
        y_task = subj.y[idx_sub].copy()
        runs_task = subj.runs[idx_sub].copy()
        splits = get_binary_loro_splits(runs_task, IMAGERY_RUNS_LR)
        n_classes = 2
        is_four_class = False
        n_comp = min(csp_n_components, 6)
    elif task == "ff_2class":
        idx_sub = np.flatnonzero(np.isin(subj.runs, IMAGERY_RUNS_FF))
        y_task = (subj.y[idx_sub] - 2).astype(np.int64)
        runs_task = subj.runs[idx_sub].copy()
        splits = get_binary_loro_splits(runs_task, IMAGERY_RUNS_FF)
        n_classes = 2
        is_four_class = False
        n_comp = min(csp_n_components, 6)
    else:
        raise ValueError(f"Unknown task {task}")

    X_task = subj.X[idx_sub]
    n_trials = len(y_task)
    oof_logits = np.zeros((n_trials, n_classes), dtype=np.float64)
    oof_raw_probs = np.zeros((n_trials, n_classes), dtype=np.float64)
    oof_inner_probs = np.zeros((n_trials, n_classes), dtype=np.float64)
    temps: list[float] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        assert len(set(runs_task[tr_idx]) & set(runs_task[te_idx])) == 0, "Run leakage detected!"
        fold_seed = seed + subj.subject_id * 10 + fold_idx

        test_logits = _fit_predict_decoder(
            decoder_name=decoder_name,
            X_train=X_task[tr_idx],
            y_train=y_task[tr_idx],
            X_test=X_task[te_idx],
            n_classes=n_classes,
            seed=fold_seed,
            csp_n_components=n_comp,
            riem_c=riem_c,
            eegnet_epochs=eegnet_epochs,
        )
        oof_logits[te_idx] = test_logits
        oof_raw_probs[te_idx] = apply_temperature(test_logits, 1.0)

        if fit_inner_temp:
            inner_splits = _inner_loro_splits(runs_task[tr_idx], is_four_class=is_four_class)
            inner_oof_logits = np.zeros((len(tr_idx), n_classes), dtype=np.float64)
            for in_idx, (in_tr, in_val) in enumerate(inner_splits):
                inner_oof_logits[in_val] = _fit_predict_decoder(
                    decoder_name=decoder_name,
                    X_train=X_task[tr_idx[in_tr]],
                    y_train=y_task[tr_idx[in_tr]],
                    X_test=X_task[tr_idx[in_val]],
                    n_classes=n_classes,
                    seed=fold_seed + 100 + in_idx,
                    csp_n_components=n_comp,
                    riem_c=riem_c,
                    eegnet_epochs=eegnet_epochs,
                )
            temp = fit_temperature(inner_oof_logits, y_task[tr_idx])
            temps.append(temp)
            oof_inner_probs[te_idx] = apply_temperature(test_logits, temp)
        else:
            temps.append(1.0)
            oof_inner_probs[te_idx] = oof_raw_probs[te_idx]

    return LOROOutput(
        subject_id=subj.subject_id,
        decoder_name=decoder_name,
        task=task,
        y_true=y_task,
        runs=runs_task,
        raw_logits=oof_logits,
        raw_probs=oof_raw_probs,
        inner_temp_probs=oof_inner_probs,
        inner_temperatures=temps,
    )


def compute_loso_dev_temperature_probs(
    outputs: list[LOROOutput],
) -> tuple[dict[int, np.ndarray], dict[int, float], float]:
    """Fit leave-one-subject-out temperature on other Dev subjects' OOF logits (zero leakage).

    Returns (per_subject_probs, per_subject_temp_used, global_dev_temp).
    """
    per_subj_probs: dict[int, np.ndarray] = {}
    per_subj_temp: dict[int, float] = {}

    for target in outputs:
        other_logits = np.concatenate(
            [o.raw_logits for o in outputs if o.subject_id != target.subject_id], axis=0
        )
        other_y = np.concatenate(
            [o.y_true for o in outputs if o.subject_id != target.subject_id], axis=0
        )
        t_other = fit_temperature(other_logits, other_y)
        per_subj_temp[target.subject_id] = t_other
        per_subj_probs[target.subject_id] = apply_temperature(target.raw_logits, t_other)

    all_logits = np.concatenate([o.raw_logits for o in outputs], axis=0)
    all_y = np.concatenate([o.y_true for o in outputs], axis=0)
    global_temp = fit_temperature(all_logits, all_y)
    return per_subj_probs, per_subj_temp, global_temp
