"""Smoke tests for cross-subject LOSO RiemTS+LR re-centering and EEGNet fine-tuning."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.cross_subject import (
    run_eegnet_group_fold,
    run_eegnet_loso_for_subject,
    run_riemann_loso_recentered,
)
from bci_study.eeg_data import SubjectEpochs


def _make_synth_subj(sid: int) -> SubjectEpochs:
    rng = np.random.default_rng(500 + sid)
    runs = np.repeat([4, 6, 8, 10, 12, 14], 15)
    y = np.tile(np.array([0] * 8 + [1] * 7 + [2] * 8 + [3] * 7), 3)
    X = rng.normal(0.0, 1e-5, size=(90, 8, 640))
    return SubjectEpochs(
        subject_id=sid,
        X=X,
        y=y,
        runs=runs,
        sfreq=160.0,
        ch_names=[f"Ch{i}" for i in range(8)],
    )


def test_cross_subject_smoke() -> None:
    subjs = {1: _make_synth_subj(1), 2: _make_synth_subj(2), 3: _make_synth_subj(3)}
    z_outs, c_outs = run_riemann_loso_recentered(subjs, [1, 2], task="4class")
    assert len(z_outs) == 2 and len(c_outs) == 2
    assert z_outs[0].raw_probs.shape == (90, 4)
    assert np.allclose(c_outs[0].raw_probs.sum(axis=1), 1.0)

    zs_out, ft_out, _ = run_eegnet_loso_for_subject(
        subjs, target_sid=1, task="4class", pretrain_epochs=2, finetune_epochs=2
    )
    assert zs_out.raw_probs.shape == (90, 4)
    assert ft_out.raw_probs.shape == (90, 4)
    assert np.allclose(ft_out.raw_probs.sum(axis=1), 1.0)

    fold_map, _ = run_eegnet_group_fold(
        subjs, target_ids=[1, 2], fold_idx=0, task="4class", pretrain_epochs=2, finetune_epochs=2
    )
    assert set(fold_map.keys()) == {1, 2}
    assert fold_map[2][1].raw_probs.shape == (90, 4)
