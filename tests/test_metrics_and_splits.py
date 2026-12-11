"""Unit tests for metrics, calibration, statistics, and LORO splits."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.eeg_data import get_binary_loro_splits, get_four_class_loro_splits
from bci_study.metrics import (
    apply_temperature,
    binomial_significant,
    expected_calibration_error,
    fit_temperature,
    holm_adjust,
    multiclass_brier_score,
    multiclass_log_loss,
    paired_wilcoxon_with_effects,
)


def test_loro_splits_disjoint_and_exhaustive() -> None:
    runs = np.repeat([4, 6, 8, 10, 12, 14], 15)
    splits4 = get_four_class_loro_splits(runs)
    assert len(splits4) == 3
    covered = []
    for tr, te in splits4:
        assert len(set(runs[tr]) & set(runs[te])) == 0
        assert len(tr) == 60 and len(te) == 30
        covered.extend(te.tolist())
    assert sorted(covered) == list(range(90))

    splits_lr = get_binary_loro_splits(runs, (4, 8, 12))
    assert len(splits_lr) == 3
    for tr, te in splits_lr:
        assert len(set(runs[tr]) & set(runs[te])) == 0
        assert len(tr) == 30 and len(te) == 15


def test_calibration_and_stats_functions() -> None:
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    probs = np.eye(4)[y] * 0.7 + 0.075
    assert 0.0 <= multiclass_brier_score(y, probs, 4) < 0.3
    assert multiclass_log_loss(y, probs) < 1.0
    assert 0.0 <= expected_calibration_error(y, probs) <= 1.0

    logits = np.log(probs)
    temp = fit_temperature(logits, y)
    assert 0.1 <= temp <= 50.0
    scaled = apply_temperature(logits, temp)
    assert np.allclose(scaled.sum(axis=1), 1.0)

    sig, pval = binomial_significant(30, 90, 0.25)
    assert sig is True and pval < 0.05
    sig2, _ = binomial_significant(29, 90, 0.25)
    assert sig2 is False

    adj = holm_adjust([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20])

    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y2 = x + 1.5
    w = paired_wilcoxon_with_effects(x, y2)
    assert w["rank_biserial_r"] == -1.0
    assert w["p_raw"] < 0.05
