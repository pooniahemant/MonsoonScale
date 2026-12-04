"""Synthetic stand-in data with the same file layout as the real archive.

The synthetic files exist so that the complete pipeline (preprocess, train,
evaluate, predict) can run in continuous integration and on machines without
access to IMD or ERA5 data. They are **not** meteorologically meaningful and
no scientific result in this repository is derived from them.

The generator draws spatially smooth random fields for every predictor, builds
coarse precipitation from a latent "moisture" field, and builds the fine-grid
target by upsampling that precipitation, adding orographic enhancement from a
synthetic elevation map and small-scale noise, and zeroing cells outside an
elliptical "land" domain (mirroring how IMD stores ocean cells as 0).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

_UNITS = {"tp": "mm day-1", "t2m": "degC", "msl": "Pa", "u10": "m s-1", "v10": "m s-1",
          "u850": "m s-1", "v850": "m s-1", "u500": "m s-1", "v500": "m s-1"}
_OFFSET_SCALE = {"t2m": (26.0, 4.0), "msl": (100600.0, 400.0), "u10": (2.5, 3.0), "v10": (1.3, 2.5),
                 "u850": (4.5, 6.0), "v850": (0.6, 3.0), "u500": (2.0, 5.0), "v500": (0.0, 3.0)}


def _smooth_noise(rng: np.random.Generator, shape: tuple[int, ...], length: float) -> np.ndarray:
    """Gaussian random fields with an isotropic spectral cut-off (last two axes)."""
    noise = rng.standard_normal(shape)
    ky = np.fft.fftfreq(shape[-2])[:, None]
    kx = np.fft.rfftfreq(shape[-1])[None, :]
    filt = np.exp(-((ky**2 + kx**2) * (length**2)))
    field = np.fft.irfft2(np.fft.rfft2(noise) * filt, s=shape[-2:])
    field /= field.std(axis=(-2, -1), keepdims=True) + 1e-12
    return field


def make_synthetic_archive(root: str | Path, years: list[int], n_lat: int = 8, n_lon: int = 9,
                           scale: int = 4, seed: int = 0,
                           variables: tuple[str, ...] = tuple(_UNITS)) -> Path:
    """Write a small synthetic archive under ``root`` and return ``root``.

    The layout matches ``configs/default.yaml``::

        era5/daily_1deg/<var>/era5_<var>_daily_<year>.nc   (124 days from 31 May, 1-degree)
        imd/rain_jjas_0p25/imd_rain_jjas_<year>.nc         (122 days from 1 Jun, 0.25-degree)
        static/elevation_0p25.nc
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    lat_c = 20.0 + np.arange(n_lat, dtype="float64")                 # coarse centres, ascending
    lon_c = 75.0 + np.arange(n_lon, dtype="float64")
    lat_f = lat_c[0] - 0.5 + 0.25 * np.arange(n_lat * scale)          # same relation as the real grids
    lon_f = lon_c[0] - 0.5 + 0.25 * np.arange(n_lon * scale)
    H, W = lat_f.size, lon_f.size

    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    land = (yy / 0.95) ** 2 + (xx / 0.9) ** 2 < 1.0
    elev = np.clip(1500 * np.exp(-((xx + 0.6) ** 2) / 0.02) + 300 * (yy + 1) + 200 * _smooth_noise(rng, (H, W), 4),
                   0, None).astype("float32")
    (root / "static").mkdir(parents=True, exist_ok=True)
    xr.Dataset({"elev": (("lat", "lon"), elev, {"units": "m"})},
               coords={"lat": lat_f, "lon": lon_f}).to_netcdf(root / "static" / "elevation_0p25.nc")

    orographic = 1.0 + elev / elev.max()
    for year in years:
        n_era = 124
        moisture = _smooth_noise(rng, (n_era, n_lat, n_lon), 3.0)
        seasonal = np.sin(np.linspace(0.2, np.pi - 0.2, n_era))[:, None, None]
        tp = (np.exp(1.2 * moisture + 1.5 * seasonal) - 1.0).clip(0, None).astype("float32") * 2.0
        fields = {"tp": tp}
        for v in variables[1:]:
            off, sc = _OFFSET_SCALE[v]
            fields[v] = (off + sc * (0.6 * moisture + 0.8 * _smooth_noise(rng, (n_era, n_lat, n_lon), 2.0))
                         ).astype("float32")
        era_time = pd.date_range(f"{year}-05-31", periods=n_era, freq="D")
        for v in variables:
            out = root / "era5" / "daily_1deg" / v
            out.mkdir(parents=True, exist_ok=True)
            # ERA5 files are stored north-to-south, like the real archive
            xr.Dataset({v: (("time", "lat", "lon"), fields[v][:, ::-1], {"units": _UNITS[v]})},
                       coords={"time": era_time, "lat": lat_c[::-1], "lon": lon_c}
                       ).to_netcdf(out / f"era5_{v}_daily_{year}.nc")

        # target: IMD day D is driven by ERA5 day D-1 (index 0 = 31 May)
        coarse = tp[:122]
        fine = np.repeat(np.repeat(coarse, scale, axis=1), scale, axis=2)
        fine = fine * orographic * np.exp(0.3 * _smooth_noise(rng, (122, H, W), 1.0))
        fine = np.where(land, fine, 0.0).astype("float32")
        out = root / "imd" / "rain_jjas_0p25"
        out.mkdir(parents=True, exist_ok=True)
        xr.Dataset({"rain": (("time", "lat", "lon"), fine, {"units": "mm day-1"})},
                   coords={"time": pd.date_range(f"{year}-06-01", periods=122, freq="D"),
                           "lat": lat_f, "lon": lon_f}).to_netcdf(out / f"imd_rain_jjas_{year}.nc")
    return root
