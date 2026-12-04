"""Diagnostics of spatial structure.

* :func:`radial_power_spectrum` - how much variance each spatial scale carries;
  smooth predictions lose power at short wavelengths.
* :func:`correlation_vs_distance` - decay of the inter-cell correlation of daily
  rainfall with separation distance (a correlogram); too-slow decay means the
  product is spatially over-coherent.
* :func:`extreme_cooccurrence_vs_distance` - probability that a cell exceeds its
  extreme threshold given that another cell at distance *d* does on the same day;
  a measure of the spatial footprint of extreme events.
"""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0


def largest_full_rectangle(valid: np.ndarray) -> tuple[slice, slice]:
    """Largest axis-aligned rectangle of all-True cells (maximal-rectangle algorithm)."""
    h, w = valid.shape
    heights = np.zeros(w, dtype=int)
    best = (0, None)
    for i in range(h):
        heights = np.where(valid[i], heights + 1, 0)
        stack: list[int] = []
        for j in range(w + 1):
            cur = heights[j] if j < w else 0
            while stack and heights[stack[-1]] >= cur:
                top = stack.pop()
                height = heights[top]
                left = stack[-1] + 1 if stack else 0
                area = height * (j - left)
                if area > best[0]:
                    best = (area, (slice(i - height + 1, i + 1), slice(left, j)))
            stack.append(j)
    if best[1] is None:
        raise ValueError("no valid cells")
    return best[1]


def radial_power_spectrum(fields: np.ndarray, dx_km: float) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged 2-D power spectrum, averaged over samples.

    Parameters
    ----------
    fields
        ``(T, h, w)`` fields on a rectangular, gap-free sub-domain.
    dx_km
        Grid spacing in km (approximately 27 km for 0.25 degree).

    Returns
    -------
    wavelength_km, power
        Power per radial wavenumber bin (bin 0, the domain mean, is dropped).
        Each field has its mean removed and a 2-D Hann window applied.
    """
    t, h, w = fields.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    f = (fields - fields.mean(axis=(1, 2), keepdims=True)) * window
    power = (np.abs(np.fft.fft2(f)) ** 2).mean(0)
    ky = np.fft.fftfreq(h, d=dx_km)
    kx = np.fft.fftfreq(w, d=dx_km)
    k = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    dk = 1.0 / (max(h, w) * dx_km)
    kbin = np.round(k / dk).astype(int)
    nbins = min(h, w) // 2
    radial = np.array([power[kbin == b].mean() for b in range(1, nbins + 1)])
    wavelength = 1.0 / (np.arange(1, nbins + 1) * dk)
    return wavelength, radial


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.deg2rad, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def sample_cells(n_cells: int, n_total: int, seed: int = 0) -> np.ndarray:
    """Reproducible random subset of land-cell indices (same subset for every product)."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, size=min(n_cells, n_total), replace=False))


def _bin_pairs(values: np.ndarray, dist: np.ndarray, bins: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(dist.shape[0], k=1)
    v, d = values[iu], dist[iu]
    ok = np.isfinite(v)
    idx = np.digitize(d[ok], bins) - 1
    return np.array([v[ok][idx == b].mean() if (idx == b).any() else np.nan for b in range(len(bins) - 1)])


def correlation_vs_distance(rain: np.ndarray, lat: np.ndarray, lon: np.ndarray, cells: np.ndarray,
                            bins_km: np.ndarray) -> np.ndarray:
    """Mean Pearson correlation of daily rainfall between pairs of ``cells`` per distance bin."""
    r = rain[:, cells].astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(r.T)
    dist = haversine_km(lat[cells][:, None], lon[cells][:, None], lat[cells][None, :], lon[cells][None, :])
    return _bin_pairs(corr, dist, bins_km)


def extreme_cooccurrence_vs_distance(rain: np.ndarray, thresholds: np.ndarray, lat: np.ndarray,
                                     lon: np.ndarray, cells: np.ndarray, bins_km: np.ndarray) -> np.ndarray:
    """Mean conditional probability P(cell j > thr_j | cell i > thr_i) per distance bin.

    Thresholds are per-cell (e.g. the observed 95th percentile of wet days in the
    training seasons), so every product is judged against the same events.
    """
    exceed = (rain[:, cells] > thresholds[cells]).astype("float64")
    joint = exceed.T @ exceed
    n_i = np.diag(joint)
    with np.errstate(invalid="ignore", divide="ignore"):
        cond = np.where(n_i[:, None] > 0, joint / n_i[:, None], np.nan)
    cond = 0.5 * (cond + cond.T)       # symmetric average of P(j|i) and P(i|j)
    dist = haversine_km(lat[cells][:, None], lon[cells][:, None], lat[cells][None, :], lon[cells][None, :])
    return _bin_pairs(cond, dist, bins_km)
