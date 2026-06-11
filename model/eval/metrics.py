"""Scoring metrics: Brier, reliability bins, skill score, bootstrap CIs.

Definitions are kept explicit and tested so the public scoreboard's numbers are
auditable.
"""
from __future__ import annotations

import numpy as np


def brier_score(y_true, y_prob) -> float:
    """Mean squared error of probabilistic forecasts. Lower is better."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean((y_prob - y_true) ** 2))


def skill_score(brier_model: float, brier_ref: float) -> float:
    """Brier skill score vs a reference. 1=perfect, 0=no better than ref, <0 worse."""
    if brier_ref == 0:
        return float("nan")
    return 1.0 - brier_model / brier_ref


def reliability_curve(y_true, y_prob, n_bins: int = 10):
    """Return (bin_centers, observed_freq, bin_counts) for a reliability diagram."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    centers, obs, counts = [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        c = int(mask.sum())
        counts.append(c)
        centers.append((lo + hi) / 2)
        obs.append(float(y_true[mask].mean()) if c else float("nan"))
    return centers, obs, counts


def bootstrap_brier_ci(y_true, y_prob, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Bootstrap CI for the Brier score."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[b] = np.mean((y_prob[idx] - y_true[idx]) ** 2)
    lo = float(np.quantile(stats, alpha / 2))
    hi = float(np.quantile(stats, 1 - alpha / 2))
    return (lo, hi)


def bootstrap_skill_ci(
    y_true, y_prob_model, y_prob_ref, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
):
    """Bootstrap CI for the skill score vs a reference forecast (paired)."""
    y_true = np.asarray(y_true, dtype=float)
    ym = np.asarray(y_prob_model, dtype=float)
    yr = np.asarray(y_prob_ref, dtype=float)
    n = len(y_true)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        bm = np.mean((ym[idx] - y_true[idx]) ** 2)
        br = np.mean((yr[idx] - y_true[idx]) ** 2)
        stats[b] = 1.0 - bm / br if br > 0 else np.nan
    lo = float(np.nanquantile(stats, alpha / 2))
    hi = float(np.nanquantile(stats, 1 - alpha / 2))
    return (lo, hi)
