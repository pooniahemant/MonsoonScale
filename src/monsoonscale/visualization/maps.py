"""Map panels on a Plate Carree projection.

Every map uses the same extent, Natural Earth coastlines and the outline of
the IMD observational domain (from the land mask). Political boundaries are
deliberately not drawn: the IMD domain outline is the only boundary shown.
"""

from __future__ import annotations

from dataclasses import dataclass

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.ticker as mticker
import numpy as np

PLATE = ccrs.PlateCarree()


@dataclass
class MapGrid:
    """Fine-grid coordinates, the land mask and the common map extent."""

    lat: np.ndarray
    lon: np.ndarray
    mask: np.ndarray
    extent: tuple[float, float, float, float] = (66.0, 98.5, 6.0, 37.6)

    @classmethod
    def from_static(cls, static) -> MapGrid:
        rows = np.where(static.mask.any(1))[0]
        cols = np.where(static.mask.any(0))[0]
        pad = 0.6
        extent = (static.lon[cols[0]] - pad, static.lon[cols[-1]] + pad,
                  static.lat[rows[0]] - pad, static.lat[rows[-1]] + pad)
        return cls(static.lat, static.lon, static.mask, tuple(float(x) for x in extent))


def add_map_axes(fig, spec, grid: MapGrid):
    """Create a GeoAxes in ``spec`` (a SubplotSpec or rect) with the common extent."""
    ax = fig.add_subplot(spec, projection=PLATE)
    ax.set_extent(grid.extent, crs=PLATE)
    return ax


def decorate(ax, grid: MapGrid, outline: bool = True, land: bool = True, coast_color: str = "#7a7a7a",
             outline_color: str = "#262626", lw: float = 0.35) -> None:
    """Coastline, light land background outside the domain and the IMD domain outline."""
    if land:
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f2f2f2", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor=coast_color, linewidth=lw, zorder=3)
    if outline:
        ax.contour(grid.lon, grid.lat, grid.mask.astype(float), levels=[0.5], colors=outline_color,
                   linewidths=lw + 0.1, transform=PLATE, zorder=4)
    ax.spines["geo"].set_linewidth(0.5)
    ax.spines["geo"].set_edgecolor("#4d4d4d")


def plot_field(ax, field: np.ndarray, lat: np.ndarray, lon: np.ndarray, cmap, norm, zorder: int = 1):
    """Cell-centred field as a rasterised mesh (keeps PDFs small)."""
    return ax.pcolormesh(lon, lat, field, cmap=cmap, norm=norm, shading="nearest", transform=PLATE,
                         rasterized=True, zorder=zorder)


def add_ticks(ax, left: bool, bottom: bool, xticks=(70, 80, 90), yticks=(10, 20, 30)) -> None:
    """Degree tick labels on outer panels only."""
    gl = ax.gridlines(crs=PLATE, draw_labels=False, linewidth=0.25, color="#bfbfbf", alpha=0.7,
                      xlocs=mticker.FixedLocator(xticks), ylocs=mticker.FixedLocator(yticks))
    gl.zorder = 2
    if left:
        ax.set_yticks(yticks, crs=PLATE)
        ax.set_yticklabels([f"{y}°N" for y in yticks])
    if bottom:
        ax.set_xticks(xticks, crs=PLATE)
        ax.set_xticklabels([f"{x}°E" for x in xticks])
    ax.tick_params(length=2, pad=1.5, labelsize=6)


def corner_text(ax, text: str, loc: str = "lower left", fontsize: float = 6.2) -> None:
    """Small annotation box in a map corner (default: over the Arabian Sea)."""
    x, ha = (0.03, "left") if "left" in loc else (0.97, "right")
    y, va = (0.03, "bottom") if "lower" in loc else (0.97, "top")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize, zorder=6,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.85})
