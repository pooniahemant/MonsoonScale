"""Benchmark tables.

``benchmark_row`` reproduces, metric for metric, the table of the original
``05_test`` notebook, which follows the evaluation design of Chandel et al. (2025,
https://doi.org/10.1029/2025JD044167):

=============  ==============================================================
RMSE, MAE      per-cell over time, then mean over land cells (mm/day)
Bias_mean      mean over cells of |bias of the mean| (mm/day)
Bias_SD        mean over cells of |SD_pred - SD_obs| (mm/day)
Bias_R95p      mean over cells of |R95pTOT_pred - R95pTOT_obs| (mm/season),
               each product thresholded at its *own* wet-day 95th percentile
Bias_R20       mean over cells of |R20mm_pred - R20mm_obs| (days/season)
Bias_active    mean over cells of |composite_pred - composite_obs| on observed
Bias_break     active / break days of the core-monsoon-zone box (mm/day)
AIMR_mean      mean all-India JJAS total (mm)
AIMR_COV%      coefficient of variation of the all-India JJAS total (%)
=============  ==============================================================

``*_signed`` columns keep the sign (positive = wetter than IMD).
"""

from __future__ import annotations

import numpy as np

from monsoonscale.evaluation import indices as ix
from monsoonscale.evaluation import metrics as mt
from monsoonscale.evaluation import variability as var

# Reference values for the test seasons from Chandel, Banerjee, Karmakar & Ghosh (2025),
# JGR: Atmospheres 130(19), e2025JD044167, https://doi.org/10.1029/2025JD044167.
# RMSE and Bias_R95p of YNet are stated in the paper's abstract; the other values were
# transcribed from the paper's figures and text in the original analysis notebook and
# should be checked against the paper before they are cited. The abstract also reports
# the paper's variants: YNet_D (atmospheric predictors) RMSE 12.25 mm, R95p bias 56.52 mm;
# YNet_DE (extreme-weighted loss) RMSE 11.97 mm, R95p bias 40.22 mm. They are not
# implemented here. Our models are independent re-implementations, so these numbers are
# context, not a controlled comparison.
REFERENCE_RESULTS = {
    "Chandel2025_YNet": {"RMSE": 12.41, "Bias_mean": 0.83, "Bias_SD": 7.78, "Bias_R95p": 78.27,
                         "Bias_R20": 6.67, "Bias_active": 1.3, "Bias_break": 1.0, "AIMR_mean": 840.58},
}
# Observed IMD statistics for the same test seasons as quoted in the paper (for a sanity check).
REFERENCE_IMD_AIMR = {"AIMR_mean": 856.44, "AIMR_COV%": 9.26}

BENCHMARK_COLUMNS = ["RMSE", "MAE", "Bias_mean", "Bias_SD", "Bias_R95p", "Bias_R20",
                     "Bias_active", "Bias_break", "AIMR_mean", "AIMR_COV%"]


def benchmark_row(pred: np.ndarray, obs: np.ndarray, years: np.ndarray, active: np.ndarray,
                  brk: np.ndarray, wet: float = 1.0, heavy: float = 20.0) -> dict[str, float]:
    """Benchmark metrics for one product (``(T, N)`` land arrays)."""
    cell = {
        "Bias_mean": mt.bias_map(pred, obs),
        "Bias_SD": mt.sd_bias_map(pred, obs),
        "Bias_R95p": ix.percentile_total(pred, years, ix.percentile_thresholds(pred, 95, wet))
        - ix.percentile_total(obs, years, ix.percentile_thresholds(obs, 95, wet)),
        "Bias_R20": ix.days_above(pred, years, heavy) - ix.days_above(obs, years, heavy),
    }
    row = {"RMSE": float(np.nanmean(mt.rmse_map(pred, obs))), "MAE": float(np.nanmean(mt.mae_map(pred, obs)))}
    for k, v in cell.items():
        row[k] = float(np.nanmean(np.abs(v)))
        row[k + "_signed"] = float(np.nanmean(v))
    for name, days in (("active", active), ("break", brk)):
        row[f"Bias_{name}"] = float(np.nanmean(np.abs(pred[days].mean(0) - obs[days].mean(0))))
    totals = var.seasonal_totals(pred, years)
    row["AIMR_mean"] = float(totals.mean())
    row["AIMR_COV%"] = float(100 * totals.std() / totals.mean())
    return row


def extended_row(pred: np.ndarray, obs: np.ndarray, years: np.ndarray, obs_indices: dict[str, np.ndarray],
                 reference_thresholds: dict[float, np.ndarray], wet: float = 1.0,
                 heavy: float = 20.0) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Extended diagnostics for one product.

    Returns the summary row and the per-cell index maps of the product.
    Index biases are signed means over land cells (positive = wetter / longer
    than IMD); ``*_pcorr`` is the spatial pattern correlation of the index map
    with the IMD map.
    """
    idx = ix.compute_indices(pred, years, reference_thresholds, wet, heavy)
    tcorr = mt.temporal_correlation_map(pred, obs)
    p_tot, o_tot = var.seasonal_totals(pred, years), var.seasonal_totals(obs, years)
    row = {
        "RMSE": float(mt.rmse_map(pred, obs).mean()),
        "MAE": float(mt.mae_map(pred, obs).mean()),
        "mean_bias": float(mt.bias_map(pred, obs).mean()),
        "relative_bias_%": float(100 * (pred.mean() - obs.mean()) / obs.mean()),
        "temporal_r": float(np.nanmean(tcorr)),
        "daily_pattern_r": float(np.nanmean(mt.daily_pattern_correlation(pred, obs))),
        "climatology_pattern_r": mt.pattern_correlation(pred.mean(0), obs.mean(0)),
        "AIMR_interannual_r": float(np.corrcoef(p_tot, o_tot)[0, 1]),
        "AIMR_sd_ratio": float(p_tot.std() / o_tot.std()),
        "interannual_r_cell": float(np.nanmean(var.interannual_correlation_map(pred, obs, years))),
    }
    for name, value in idx.items():
        diff = value - obs_indices[name]
        row[f"{name}_bias"] = float(np.nanmean(diff))
        row[f"{name}_pcorr"] = mt.pattern_correlation(value, obs_indices[name])
    return row, idx
