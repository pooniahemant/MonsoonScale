"""Readers for the raw seasonal NetCDF files (ERA5 predictors, IMD rainfall, elevation).

File layout (see ``data/README.md``)::

    era5/daily_1deg/<var>/era5_<var>_daily_<year>.nc   31 May - 1 Oct, 124 days, lat 39..6, lon 66..101
    imd/rain_jjas_0p25/imd_rain_jjas_<year>.nc         1 Jun - 30 Sep, 122 days, lat 5.5..39.25, lon 65.5..101.25
    static/elevation_0p25.nc                          variable ``elev`` (m) on the IMD grid

All arrays are returned with latitude increasing (south to north).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


@dataclass(frozen=True)
class SourceLayout:
    """Where the raw files live and how the seasonal window is defined."""

    era5_dir: Path
    imd_dir: Path
    elevation_file: Path
    era5_file_pattern: str = "{var}/era5_{var}_daily_{year}.nc"
    imd_file_pattern: str = "imd_rain_jjas_{year}.nc"
    imd_variable: str = "rain"
    era5_first_day: str = "05-31"
    era5_lag_days: int = 1
    season_days: int = 122

    @classmethod
    def from_config(cls, cfg: dict) -> SourceLayout:
        d, p = cfg["data"], cfg["paths"]
        return cls(
            era5_dir=Path(p["era5_dir"]),
            imd_dir=Path(p["imd_dir"]),
            elevation_file=Path(p["elevation_file"]),
            era5_file_pattern=d["era5_file_pattern"],
            imd_file_pattern=d["imd_file_pattern"],
            imd_variable=d.get("imd_variable", "rain"),
            era5_first_day=d.get("era5_first_day", "05-31"),
            era5_lag_days=int(d["era5_lag_days"]),
            season_days=int(d["season_days"]),
        )

    def era5_path(self, var: str, year: int) -> Path:
        return self.era5_dir / self.era5_file_pattern.format(var=var, year=year)

    def imd_path(self, year: int) -> Path:
        return self.imd_dir / self.imd_file_pattern.format(year=year)

    def missing_files(self, variables: list[str], years: list[int]) -> list[Path]:
        """Return every expected input file that does not exist."""
        missing = [self.era5_path(v, y) for v in variables for y in years if not self.era5_path(v, y).exists()]
        missing += [self.imd_path(y) for y in years if not self.imd_path(y).exists()]
        return missing


def load_era5_season(layout: SourceLayout, var: str, year: int) -> np.ndarray:
    """Load one ERA5 predictor for one season, aligned with the IMD days.

    The ERA5 file starts on ``era5_first_day`` (31 May). With
    ``era5_lag_days = 1``, ERA5 days 31 May-29 Sep are returned so that
    element ``i`` pairs with IMD day ``1 Jun + i``.

    Returns
    -------
    numpy.ndarray
        ``(season_days, n_lat, n_lon)`` float32, latitude ascending, in the
        file's physical units (tp mm/day, t2m degC, msl Pa, winds m/s).
    """
    with xr.open_dataset(layout.era5_path(var, year)) as ds:
        da = ds[list(ds.data_vars)[0]].sortby("lat")
        first = pd.Timestamp(da.time.values[0]).strftime("%m-%d")
        if first != layout.era5_first_day:
            raise ValueError(f"{var} {year}: file starts on {first}, expected {layout.era5_first_day}")
        start = 1 - layout.era5_lag_days
        if start < 0:
            raise ValueError("era5_lag_days > 1 needs files that start earlier than 31 May")
        values = da.values[start:start + layout.season_days].astype("float32")
    if values.shape[0] != layout.season_days:
        raise ValueError(f"{var} {year}: only {values.shape[0]} days after alignment")
    return values


def load_imd_season(layout: SourceLayout, year: int) -> tuple[np.ndarray, np.ndarray]:
    """Load one season of IMD rainfall (mm/day) and its dates.

    Ocean, padding and missing cells are stored as 0 in these files; use the
    land mask to exclude them.
    """
    with xr.open_dataset(layout.imd_path(year)) as ds:
        da = ds[layout.imd_variable].sortby("lat")
        values = da.values.astype("float32")
        dates = da.time.values
    if values.shape[0] != layout.season_days:
        raise ValueError(f"IMD {year}: {values.shape[0]} days, expected {layout.season_days}")
    return values, dates


def load_grid(layout: SourceLayout, year: int) -> dict[str, np.ndarray]:
    """Return coarse (ERA5) and fine (IMD) grid coordinates, latitude ascending."""
    with xr.open_dataset(layout.imd_path(year)) as ds:
        fine = ds.sortby("lat")
        lat_f, lon_f = fine.lat.values.astype("float64"), fine.lon.values.astype("float64")
    with xr.open_dataset(layout.era5_path("tp", year)) as ds:
        coarse = ds.sortby("lat")
        lat_c, lon_c = coarse.lat.values.astype("float64"), coarse.lon.values.astype("float64")
    return {"lat_fine": lat_f, "lon_fine": lon_f, "lat_coarse": lat_c, "lon_coarse": lon_c}


def load_elevation(layout: SourceLayout) -> np.ndarray:
    """Surface elevation (m, >= 0) on the IMD grid, latitude ascending."""
    with xr.open_dataset(layout.elevation_file) as ds:
        return ds["elev"].sortby("lat").values.astype("float32")
