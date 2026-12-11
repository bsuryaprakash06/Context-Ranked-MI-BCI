"""Fast smoke tests for LORO decoder pipeline and LOSO calibration on synthetic data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.decoders import compute_loso_dev_temperature_probs, run_subject_loro
from bci_study.eeg_data import SubjectEpochs


def _make_synthetic_subject(subject_id: int) -> SubjectEpochs:
    rng = np.random.default_rng(100 + subject_id)
    runs = np.repeat([4, 6, 8, 10, 12, 14], 15)
    y = np.tile(np.array([0] * 8 + [1] * 7 + [2] * 8 + [3] * 7), 3)
    X = rng.normal(0.0, 1e-5, size=(90, 8, 640))
    return SubjectEpochs(
        subject_id=subject_id,
        X=X,
        y=y,
        runs=runs,
        sfreq=160.0,
        ch_names=[f"Ch{i}" for i in range(8)],
    )


def test_all_three_decoders_smoke() -> None:
    s1 = _make_synthetic_subject(1)
    s2 = _make_synthetic_subject(2)

    for dec in ("CSP+LDA", "RiemTS+LR", "EEGNet"):
        epochs = 3 if dec == "EEGNet" else 80
        out1 = run_subject_loro(s1, dec, task="4class", csp_n_components=4, eegnet_epochs=epochs)
        out2 = run_subject_loro(s2, dec, task="4class", csp_n_components=4, eegnet_epochs=epochs)
        assert out1.raw_probs.shape == (90, 4)
        assert np.allclose(out1.raw_probs.sum(axis=1), 1.0)
        probs_map, temps, glob_t = compute_loso_dev_temperature_probs([out1, out2])
        assert 0.1 <= glob_t <= 50.0
        assert np.allclose(probs_map[1].sum(axis=1), 1.0)
        assert len(temps) == 2

    out_lr = run_subject_loro(s1, "RiemTS+LR", task="lr_2class", csp_n_components=4)
    assert out_lr.raw_probs.shape == (45, 2)
    assert set(out_lr.runs.tolist()) == {4, 8, 12}
