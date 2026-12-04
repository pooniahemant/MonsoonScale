"""Region masks on the 0.25-degree IMD grid.

Regions are simple latitude/longitude boxes (optionally an elevation
threshold). They are approximations, not the official IMD meteorological
subdivisions or homogeneous regions, and are labelled as such in figures.
"""

from __future__ import annotations

import numpy as np


def box_mask(lat: np.ndarray, lon: np.ndarray, lat_range: tuple[float, float],
             lon_range: tuple[float, float]) -> np.ndarray:
    """``(H, W)`` boolean mask of grid points inside an inclusive lat/lon box."""
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    return ((lat2d >= lat_range[0]) & (lat2d <= lat_range[1])
            & (lon2d >= lon_range[0]) & (lon2d <= lon_range[1]))


def region_mask(spec: dict, lat: np.ndarray, lon: np.ndarray, land: np.ndarray,
                elevation_m: np.ndarray | None = None) -> np.ndarray:
    """Mask for one region specification ``{lat: [a, b], lon: [c, d], min_elevation_m: e}``."""
    m = land.copy()
    if "lat" in spec or "lon" in spec:
        m &= box_mask(lat, lon, tuple(spec.get("lat", (-90, 90))), tuple(spec.get("lon", (-180, 360))))
    if "min_elevation_m" in spec:
        if elevation_m is None:
            raise ValueError("an elevation threshold needs elevation_m")
        m &= elevation_m > float(spec["min_elevation_m"])
    return m


def partition_regions(specs: list[dict], lat: np.ndarray, lon: np.ndarray, land: np.ndarray,
                      elevation_m: np.ndarray | None = None, rest_name: str = "Other") -> dict[str, np.ndarray]:
    """Assign every land cell to the first region in ``specs`` that contains it.

    Cells matched by no region go to ``rest_name`` (omitted if empty).
    """
    taken = np.zeros_like(land)
    out: dict[str, np.ndarray] = {}
    for spec in specs:
        m = region_mask(spec, lat, lon, land, elevation_m) & ~taken
        out[spec["name"]] = m
        taken |= m
    rest = land & ~taken
    if rest.any():
        out[rest_name] = rest
    return out
