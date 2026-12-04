"""Point-wise verification metrics.

Conventions: ``pred`` and ``obs`` are ``(T, N)`` arrays of daily rainfall
(mm/day) at the ``N`` valid land cells. Map-valued functions return one value
per cell, ``(N,)``. Domain summaries are unweighted means over cells (all
cells are 0.25 x 0.25 degree; area weighting changes India-wide means by less
than the precision reported).
"""

from __future__ import annotations

import numpy as np


def rmse_map(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Root-mean-square error over time at each cell (mm/day)."""
    return np.sqrt(((pred - obs) ** 2).mean(0))


def mae_map(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Mean absolute error over time at each cell (mm/day)."""
    return np.abs(pred - obs).mean(0)


def bias_map(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Mean error (prediction minus observation) at each cell (mm/day)."""
    return pred.mean(0) - obs.mean(0)


def sd_bias_map(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Difference in day-to-day standard deviation at each cell (mm/day)."""
    return pred.std(0) - obs.std(0)


def temporal_correlation_map(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Pearson correlation of the daily series at each cell. NaN where either series is constant."""
    p = pred - pred.mean(0)
    o = obs - obs.mean(0)
    denom = np.sqrt((p**2).sum(0) * (o**2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (p * o).sum(0) / denom, np.nan)


def pattern_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Centred spatial (pattern) correlation between two maps given as ``(N,)`` vectors."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    denom = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / denom) if denom > 0 else float("nan")   # NaN for a constant map


def daily_pattern_correlation(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Centred pattern correlation for each day, ``(T,)``. NaN for spatially constant days."""
    p = pred - pred.mean(1, keepdims=True)
    o = obs - obs.mean(1, keepdims=True)
    denom = np.sqrt((p**2).sum(1) * (o**2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (p * o).sum(1) / denom, np.nan)


def conditional_errors(pred: np.ndarray, obs: np.ndarray, bins: list[float]) -> dict[str, np.ndarray]:
    """Bias, RMSE and sample count of ``pred`` in classes of observed intensity.

    ``bins`` are class edges in mm/day; the last class is open-ended.
    """
    p, o = pred.ravel(), obs.ravel()
    edges = list(bins) + [np.inf]
    out = {"lower": np.array(bins, float), "bias": [], "rmse": [], "count": [], "obs_mean": [], "pred_mean": []}
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (o >= lo) & (o < hi)
        d = p[sel].astype("float64") - o[sel]
        out["bias"].append(d.mean() if sel.any() else np.nan)
        out["rmse"].append(np.sqrt((d**2).mean()) if sel.any() else np.nan)
        out["count"].append(int(sel.sum()))
        out["obs_mean"].append(o[sel].mean() if sel.any() else np.nan)
        out["pred_mean"].append(p[sel].mean() if sel.any() else np.nan)
    return {k: np.asarray(v) for k, v in out.items()}
