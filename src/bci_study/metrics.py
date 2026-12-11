"""Calibration, classification, bootstrap CI, binomial test, and Wilcoxon-Holm statistics."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import binomtest, wilcoxon


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    """Compute multi-class Brier score: mean over samples of sum_k (p_k - y_k)^2."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    one_hot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def multiclass_log_loss(y_true: np.ndarray, probs: np.ndarray, eps: float = 1e-12) -> float:
    """Compute clipped multi-class cross-entropy (log-loss)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(probs[np.arange(len(y_true)), y_true])))


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute top-class Expected Calibration Error (ECE) over equal-width bins."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit a single scalar temperature T > 0 minimizing NLL on calibration logits."""
    logits = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)

    def nll(log_t: float) -> float:
        temp = float(np.exp(log_t))
        scaled = logits / temp
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        log_probs = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
        return float(-np.mean(log_probs[np.arange(len(y_true)), y_true]))

    res = minimize_scalar(nll, bounds=(np.log(0.1), np.log(50.0)), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Convert raw logits to calibrated probabilities via temperature scaling."""
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    return softmax(scaled, axis=1)


def probs_to_logits(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Recover centered log-probabilities as logits from probability outputs."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    log_p = np.log(clipped)
    return log_p - np.mean(log_p, axis=1, keepdims=True)


def binomial_significant(n_correct: int, n_trials: int, chance: float, alpha: float = 0.05) -> tuple[bool, float]:
    """Return (is_significant, p_value) for one-sided exact binomial test above chance."""
    pval = float(binomtest(int(n_correct), int(n_trials), float(chance), alternative="greater").pvalue)
    return (pval < alpha), pval


def bootstrap_ci_mean(
    values: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute subject-level percentile bootstrap CI for the mean."""
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def summarize_subject_metric(values: np.ndarray, seed: int = 42) -> dict:
    """Return mean, SD, median, IQR, min, max, and 95% bootstrap CI across subjects."""
    arr = np.asarray(values, dtype=np.float64)
    ci_lo, ci_hi = bootstrap_ci_mean(arr, seed=seed)
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "iqr": float(q75 - q25),
        "q25": float(q25),
        "q75": float(q75),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
    }


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down adjustment to a family of p-values."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = min(1.0, pvalues[idx] * (m - rank))
        running_max = max(running_max, cand)
        adjusted[idx] = running_max
    return [float(x) for x in adjusted]


def paired_wilcoxon_with_effects(x: np.ndarray, y: np.ndarray) -> dict:
    """Compute paired Wilcoxon signed-rank test, rank-biserial r, and Cohen's d_z for (x - y)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    diff = x - y
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    cohens_dz = float(mean_diff / sd_diff) if sd_diff > 0 else 0.0

    nz = diff[diff != 0.0]
    n_nz = len(nz)
    if n_nz == 0:
        return {
            "n_subjects": int(len(diff)),
            "n_nonzero": 0,
            "mean_diff": mean_diff,
            "sd_diff": sd_diff,
            "cohens_dz": cohens_dz,
            "rank_biserial_r": 0.0,
            "statistic": 0.0,
            "p_raw": 1.0,
        }

    res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
    # Compute signed rank sums for matched-pairs rank-biserial correlation
    ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
    # Handle ties accurately via scipy.stats.rankdata
    from scipy.stats import rankdata

    ranks = rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    total_rank = w_pos + w_neg
    rank_biserial = float((w_pos - w_neg) / total_rank) if total_rank > 0 else 0.0

    return {
        "n_subjects": int(len(diff)),
        "n_nonzero": int(n_nz),
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "cohens_dz": cohens_dz,
        "rank_biserial_r": rank_biserial,
        "statistic": float(res.statistic),
        "p_raw": float(res.pvalue),
    }
