"""Seasonal (JJAS) precipitation indices in the spirit of the ETCCDI definitions.

All indices are computed per monsoon season (1 June - 30 September, 122 days)
and then averaged over the seasons in the evaluation period, so they are
*seasonal*, not annual, versions of the ETCCDI indices. Spells and running
sums never cross from one season to the next.

Inputs are ``(T, N)`` daily rainfall at the land cells and a ``(T,)`` vector of
season years. Outputs are ``(N,)`` maps (mean over seasons) unless stated.

Definitions
-----------
wet day          rain >= 1 mm
wet-day freq.    fraction of season days that are wet
R20mm            number of days with rain > 20 mm
CDD / CWD        longest run of dry (< 1 mm) / wet (>= 1 mm) days in the season
Rx1day / Rx5day  largest 1-day / consecutive 5-day total in the season
RxxpTOT          total rain in the season from wet days whose rain exceeds a
                 per-cell threshold (the xx-th percentile of wet-day rain);
                 two threshold choices are supported, see :func:`percentile_thresholds`
"""

from __future__ import annotations

import warnings

import numpy as np


def _per_season(values: np.ndarray, years: np.ndarray, func) -> np.ndarray:
    """Apply ``func`` to each season's ``(t, N)`` block; returns ``(n_seasons, N)``."""
    return np.stack([func(values[years == y]) for y in np.unique(years)])


def seasonal_total(rain: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Mean JJAS total (mm/season)."""
    return _per_season(rain, years, lambda r: r.sum(0)).mean(0)


def wet_day_frequency(rain: np.ndarray, years: np.ndarray, wet: float = 1.0) -> np.ndarray:
    """Mean fraction of wet days per season (0-1)."""
    return _per_season(rain, years, lambda r: (r >= wet).mean(0)).mean(0)


def days_above(rain: np.ndarray, years: np.ndarray, threshold: float = 20.0) -> np.ndarray:
    """Mean number of days per season with rain above ``threshold`` (R20mm by default)."""
    return _per_season(rain, years, lambda r: (r > threshold).sum(0)).mean(0)


def _longest_run(flags: np.ndarray) -> np.ndarray:
    """Longest run of True along axis 0 for every column of a ``(t, N)`` boolean array."""
    run = np.zeros(flags.shape[1], dtype=np.int32)
    best = np.zeros(flags.shape[1], dtype=np.int32)
    for row in flags:
        run = np.where(row, run + 1, 0)
        np.maximum(best, run, out=best)
    return best


def consecutive_dry_days(rain: np.ndarray, years: np.ndarray, wet: float = 1.0) -> np.ndarray:
    """CDD: mean (over seasons) of the longest dry spell, in days."""
    return _per_season(rain < wet, years, _longest_run).mean(0)


def consecutive_wet_days(rain: np.ndarray, years: np.ndarray, wet: float = 1.0) -> np.ndarray:
    """CWD: mean (over seasons) of the longest wet spell, in days."""
    return _per_season(rain >= wet, years, _longest_run).mean(0)


def rx1day(rain: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Mean (over seasons) of the seasonal maximum daily rainfall (mm)."""
    return _per_season(rain, years, lambda r: r.max(0)).mean(0)


def rx5day(rain: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Mean (over seasons) of the seasonal maximum 5-day total (mm)."""

    def season_max(r: np.ndarray) -> np.ndarray:
        c = np.cumsum(np.vstack([np.zeros((1, r.shape[1]), r.dtype), r.astype("float64")]), axis=0)
        return (c[5:] - c[:-5]).max(0)

    return _per_season(rain, years, season_max).mean(0)


def percentile_thresholds(rain: np.ndarray, q: float, wet: float = 1.0) -> np.ndarray:
    """Per-cell ``q``-th percentile of wet-day rainfall (NaN for cells without wet days).

    Two uses:

    * *self thresholds*: pass the product's own evaluation-period rainfall. This
      is the definition behind the benchmark table (``Bias_R95p``) and the
      original notebook.
    * *reference thresholds*: pass IMD rainfall from the training seasons, then
      apply the same thresholds to every product with :func:`percentile_total`.
      This follows the ETCCDI practice of a fixed base period and uses no
      information from the test seasons.
    """
    wet_rain = np.where(rain >= wet, rain, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(wet_rain, q, axis=0)


def percentile_total(rain: np.ndarray, years: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """RxxpTOT: mean (over seasons) of rain summed over days with rain > threshold (mm/season).

    Cells with a NaN threshold contribute 0, as in the original implementation.
    """
    above = np.where(rain > thresholds, rain, 0.0)
    return _per_season(above, years, lambda r: r.sum(0)).mean(0)


def compute_indices(rain: np.ndarray, years: np.ndarray, reference_thresholds: dict[float, np.ndarray],
                    wet: float = 1.0, heavy: float = 20.0) -> dict[str, np.ndarray]:
    """All seasonal index maps for one product.

    ``reference_thresholds`` maps a percentile (e.g. 95) to its per-cell
    threshold from the reference period.
    """
    out = {
        "seasonal_total": seasonal_total(rain, years),
        "wet_day_frequency": wet_day_frequency(rain, years, wet),
        "R20mm": days_above(rain, years, heavy),
        "CDD": consecutive_dry_days(rain, years, wet),
        "CWD": consecutive_wet_days(rain, years, wet),
        "Rx1day": rx1day(rain, years),
        "Rx5day": rx5day(rain, years),
    }
    for q, thr in reference_thresholds.items():
        out[f"R{q:g}pTOT"] = percentile_total(rain, years, thr)
    return out
