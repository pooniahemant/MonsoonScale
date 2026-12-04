"""Figure style: typography, colours, colour maps and export.

Design rules used throughout:

* sans-serif type at 7-8 pt for a 183 mm (7.2 in) double-column width;
* the Okabe-Ito palette for products (distinguishable with colour-vision deficiency);
* perceptually uniform cmocean maps for fields, ColorBrewer BrBG for wet/dry
  differences, never rainbow maps;
* discrete colour levels so that values can be read from the colour bar;
* every figure saved as vector PDF (map rasters embedded) and PNG, plus a
  down-sampled PNG for the web.
"""

from __future__ import annotations

from pathlib import Path

import cmocean
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

DOUBLE_COLUMN_IN = 7.2
SINGLE_COLUMN_IN = 3.5

PRODUCT_COLORS = {
    "IMD": "#1a1a1a",
    "ynet_lean9": "#0072B2",
    "ynet_tp": "#56B4E9",
    "ERA5_1deg_bilinear": "#E69F00",
    "ERA5_1deg_bicubic": "#D55E00",
}
PRODUCT_STYLES = {
    "IMD": {"lw": 1.6, "ls": "-", "zorder": 5},
    "ynet_lean9": {"lw": 1.3, "ls": "-", "zorder": 4},
    "ynet_tp": {"lw": 1.0, "ls": "--", "zorder": 3},
    "ERA5_1deg_bilinear": {"lw": 1.0, "ls": "-", "zorder": 2},
    "ERA5_1deg_bicubic": {"lw": 1.0, "ls": ":", "zorder": 2},
}

GROUP_COLORS = {"precipitation": "#0072B2", "surface": "#009E73", "atmosphere": "#CC79A7", "static": "#6b6b6b"}

PRECIP_LEVELS = [0, 1, 2.5, 5, 10, 20, 35, 50, 75, 100, 150, 200]
CLIM_LEVELS = [0, 1, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30]


def apply_style() -> None:
    """Set matplotlib rcParams for all MonsoonScale figures."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#1a1a1a",
        "axes.titleweight": "regular",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "lines.linewidth": 1.0,
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.4,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "image.interpolation": "nearest",
        "mathtext.default": "regular",
    })


def discrete(cmap, levels, extend: str = "max") -> tuple[ListedColormap, BoundaryNorm]:
    """Discrete colour map and norm for ``levels`` (bins between successive levels)."""
    base = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    n_extra = {"neither": 0, "min": 1, "max": 1, "both": 2}[extend]
    n = len(levels) - 1 + n_extra
    colors = base(np.linspace(0.04, 0.98, n))
    cm = ListedColormap(colors)
    return cm, BoundaryNorm(levels, cm.N, extend=extend)


def precip_cmap():
    """White-to-dark-blue/green sequential map for rainfall amounts."""
    return cmocean.cm.rain


def diverging_wet_dry():
    """Brown (drier) to blue-green (wetter) diverging map for rainfall differences."""
    return plt.get_cmap("BrBG")


def error_cmap():
    return cmocean.cm.amp


def elevation_cmap():
    return cmocean.tools.crop_by_percent(cmocean.cm.topo, 50, which="min")


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.02, fontsize: float = 9, **kwargs) -> None:
    """Bold lower-case panel letter at the top-left corner of ``ax``."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=fontsize, fontweight="bold", va="bottom", ha="right",
            **kwargs)


def save_figure(fig, name: str, figures_dir: str | Path, formats=("pdf", "png"), dpi: int = 300,
                web_width_px: int = 1600) -> dict[str, Path]:
    """Save ``fig`` in full resolution and as a compact PNG.

    Writes ``<figures_dir>/full_resolution/<name>.<fmt>`` for every format in
    ``formats`` (e.g. a vector PDF and a 300-dpi PNG; not tracked by git) and an
    optimised ``<figures_dir>/<name>.png`` of width ``web_width_px``, which is the
    version kept in the repository.
    """
    from PIL import Image

    figures_dir = Path(figures_dir)
    pub, web = figures_dir / "full_resolution", figures_dir
    pub.mkdir(parents=True, exist_ok=True)
    web.mkdir(parents=True, exist_ok=True)
    out = {}
    for fmt in formats:
        path = pub / f"{name}.{fmt}"
        fig.savefig(path, dpi=dpi, metadata={"Creator": "MonsoonScale"} if fmt == "pdf" else None)
        out[fmt] = path
    if "png" in out:
        img = Image.open(out["png"]).convert("RGB")
        if img.width > web_width_px:
            img = img.resize((web_width_px, round(img.height * web_width_px / img.width)), Image.LANCZOS)
        web_path = web / f"{name}.png"
        img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
            web_path, optimize=True)
        out["web"] = web_path
    plt.close(fig)
    return out
