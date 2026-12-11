"""EEG loading, bandpass filtering, epoch extraction, and LORO fold generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np

from bci_study.config import (
    ALL_IMAGERY_RUNS,
    CLASS_NAMES,
    DATA_DIR,
    EXPECTED_SFREQ,
    IMAGERY_RUNS_FF,
    IMAGERY_RUNS_LR,
    TMIN,
)
from bci_study.data_audit import get_run_path

# Half-open 4.0s window: 640 samples at 160 Hz ([0.0, 3.99375] s)
TMAX_HALF_OPEN = 4.0 - (1.0 / EXPECTED_SFREQ)

# Paired leave-one-run-out folds across the two task blocks
FOUR_CLASS_LORO_FOLDS: tuple[tuple[int, int], ...] = (
    (4, 6),
    (8, 10),
    (12, 14),
)


@dataclass
class SubjectEpochs:
    """Epoched imagery data for a single subject with run provenance."""

    subject_id: int
    X: np.ndarray        # shape (n_trials, n_channels, n_times), float64
    y: np.ndarray        # shape (n_trials,), int64 in {0, 1, 2, 3}
    runs: np.ndarray     # shape (n_trials,), int64 run ID in {4, 6, 8, 10, 12, 14}
    sfreq: float
    ch_names: list[str]


def load_subject_epochs(
    subject_id: int,
    l_freq: float,
    h_freq: float,
    data_dir: Path = DATA_DIR,
) -> SubjectEpochs:
    """Load, standardize, bandpass-filter, and epoch all 6 imagery runs for a subject."""
    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    run_list: list[np.ndarray] = []
    ch_names: list[str] = []

    for run in ALL_IMAGERY_RUNS:
        edf_path = get_run_path(subject_id, run, data_dir=data_dir)
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
        mne.datasets.eegbci.standardize(raw)
        if not ch_names:
            ch_names = list(raw.ch_names)

        # Bandpass continuous run before epoching to prevent edge transients in trials
        raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin", verbose="ERROR")

        events, event_id = mne.events_from_annotations(
            raw, event_id={"T1": 1, "T2": 2}, verbose="ERROR"
        )
        epochs = mne.Epochs(
            raw,
            events,
            event_id=event_id,
            tmin=TMIN,
            tmax=TMAX_HALF_OPEN,
            baseline=None,
            preload=True,
            verbose="ERROR",
        )
        data = epochs.get_data(copy=True)  # (n_ep, 64, 640)
        raw_codes = epochs.events[:, 2]

        if run in IMAGERY_RUNS_LR:
            # 0 = left_fist (T1), 1 = right_fist (T2)
            labels = np.where(raw_codes == 1, 0, 1).astype(np.int64)
        elif run in IMAGERY_RUNS_FF:
            # 2 = both_fists (T1), 3 = both_feet (T2)
            labels = np.where(raw_codes == 1, 2, 3).astype(np.int64)
        else:
            raise ValueError(f"Unexpected run {run}")

        X_list.append(data)
        y_list.append(labels)
        run_list.append(np.full(len(labels), run, dtype=np.int64))

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    runs = np.concatenate(run_list, axis=0)
    return SubjectEpochs(
        subject_id=subject_id,
        X=X,
        y=y,
        runs=runs,
        sfreq=EXPECTED_SFREQ,
        ch_names=ch_names,
    )


def get_four_class_loro_splits(runs: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 3 run-paired leave-one-run-out (train_idx, test_idx) splits for 4-class data."""
    splits = []
    for test_pair in FOUR_CLASS_LORO_FOLDS:
        test_mask = np.isin(runs, test_pair)
        train_idx = np.flatnonzero(~test_mask)
        test_idx = np.flatnonzero(test_mask)
        splits.append((train_idx, test_idx))
    return splits


def get_binary_loro_splits(
    runs: np.ndarray,
    block_runs: tuple[int, int, int],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 3 leave-one-run-out (train_idx, test_idx) splits within one 3-run task block."""
    block_mask = np.isin(runs, block_runs)
    splits = []
    for held_run in block_runs:
        test_mask = runs == held_run
        train_mask = block_mask & (~test_mask)
        splits.append((np.flatnonzero(train_mask), np.flatnonzero(test_mask)))
    return splits
