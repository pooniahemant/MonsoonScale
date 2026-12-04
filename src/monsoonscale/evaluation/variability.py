"""Seasonal-cycle, intraseasonal and interannual variability diagnostics.

``rain`` arrays are ``(T, N)`` daily rainfall at land cells; ``years`` is ``(T,)``.
"All-India" quantities are unweighted means over the IMD land cells.
"""

from __future__ import annotations

import numpy as np


def all_india_daily(rain: np.ndarray) -> np.ndarray:
    """Land-mean daily rainfall, ``(T,)`` mm/day."""
    return rain.mean(1)


def seasonal_totals(rain: np.ndarray, years: np.ndarray) -> np.ndarray:
    """All-India JJAS rainfall per season (mm): the sum over days of the land-mean.

    This is the AIMR definition of the original notebook.
    """
    daily = all_india_daily(rain)
    return np.array([daily[years == y].sum() for y in np.unique(years)])


def mean_annual_cycle(rain: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Land-mean rainfall for each day of the season, averaged over seasons, ``(122,)``."""
    daily = all_india_daily(rain)
    return np.stack([daily[years == y] for y in np.unique(years)]).mean(0)


def monthly_means(rain: np.ndarray, months: np.ndarray, n_months: int = 4) -> np.ndarray:
    """Land-mean rainfall per month (0 = June), ``(n_months,)`` mm/day."""
    daily = all_india_daily(rain)
    return np.array([daily[months == m].mean() for m in range(n_months)])


def interannual_correlation_map(pred: np.ndarray, obs: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Correlation over seasons between predicted and observed JJAS totals at each cell, ``(N,)``."""
    p = np.stack([pred[years == y].sum(0) for y in np.unique(years)])
    o = np.stack([obs[years == y].sum(0) for y in np.unique(years)])
    p, o = p - p.mean(0), o - o.mean(0)
    denom = np.sqrt((p**2).sum(0) * (o**2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (p * o).sum(0) / denom, np.nan)


def spells(flags: np.ndarray, years: np.ndarray, min_days: int = 3) -> np.ndarray:
    """Keep only runs of at least ``min_days`` consecutive True values within each season."""
    keep = np.zeros_like(flags, dtype=bool)
    for y in np.unique(years):
        idx = np.where(years == y)[0]
        f = flags[idx]
        i = 0
        while i < len(f):
            if f[i]:
                j = i
                while j < len(f) and f[j]:
                    j += 1
                if j - i >= min_days:
                    keep[idx[i:j]] = True
                i = j
            else:
                i += 1
    return keep


def active_break_days(region_series: np.ndarray, years: np.ndarray, sd_threshold: float = 1.0,
                      min_days: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Active and break days from observed regional rainfall.

    The daily regional series is standardised over the evaluation period. Active
    (break) days are runs of at least ``min_days`` days above ``+sd_threshold``
    (below ``-sd_threshold``) standard deviations. The same observed days are
    used to composite every product.
    """
    z = (region_series - region_series.mean()) / region_series.std()
    return spells(z > sd_threshold, years, min_days), spells(z < -sd_threshold, years, min_days)


def composite_anomaly(rain: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Mean rainfall on ``days`` minus the product's own mean over all days, ``(N,)``."""
    return rain[days].mean(0) - rain.mean(0)


def wet_dry_seasons(obs: np.ndarray, years: np.ndarray, sd_threshold: float = 1.0
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seasons whose observed all-India total is above/below +-``sd_threshold`` SD.

    Returns ``(unique_years, wet_years, dry_years)``.
    """
    totals = seasonal_totals(obs, years)
    z = (totals - totals.mean()) / totals.std()
    uy = np.unique(years)
    return uy, uy[z > sd_threshold], uy[z < -sd_threshold]


def seasonal_anomaly_composite(rain: np.ndarray, years: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Mean JJAS-total anomaly (mm) at each cell over the ``selected`` seasons."""
    totals = np.stack([rain[years == y].sum(0) for y in np.unique(years)])
    sel = np.isin(np.unique(years), selected)
    return totals[sel].mean(0) - totals.mean(0)
