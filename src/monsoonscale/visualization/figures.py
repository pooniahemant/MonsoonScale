"""Publication figures, all computed from the evaluation data.

Each ``figN_*`` function takes an :class:`~monsoonscale.evaluation.pipeline.EvaluationData`
(and the evaluation config) and returns a matplotlib figure. ``make_all_figures``
renders and saves every figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

from monsoonscale.data.dataset import load_split
from monsoonscale.data.preprocess import inverse_tp_transform
from monsoonscale.evaluation import indices as ix
from monsoonscale.evaluation import metrics as mt
from monsoonscale.evaluation import spatial as sp
from monsoonscale.evaluation import variability as var
from monsoonscale.evaluation.pipeline import ANALYSIS_REGIONS, EvaluationData, reference_thresholds
from monsoonscale.evaluation.regions import partition_regions
from monsoonscale.utils.logging import get_logger
from monsoonscale.visualization import maps as mp
from monsoonscale.visualization.style import (
    CLIM_LEVELS,
    DOUBLE_COLUMN_IN,
    GROUP_COLORS,
    PRECIP_LEVELS,
    PRODUCT_COLORS,
    PRODUCT_STYLES,
    apply_style,
    discrete,
    diverging_wet_dry,
    elevation_cmap,
    error_cmap,
    panel_label,
    precip_cmap,
    save_figure,
)

log = get_logger(__name__)

MM_DAY = "mm day$^{-1}$"
SHORT_LABELS = {"ynet_lean9": "Y-Net\n9-var", "ynet_tp": "Y-Net\ntp-only",
                "ERA5_1deg_bilinear": "Bilinear", "ERA5_1deg_bicubic": "Bicubic"}
LETTERS = "abcdefghijklmnopqrstuvwxyz"

PREDICTOR_INFO = {
    "tp": ("Total precipitation", "precipitation", MM_DAY),
    "t2m": ("2 m temperature", "surface", "°C"),
    "msl": ("Mean sea-level pressure", "surface", "hPa"),
    "u10": ("10 m zonal wind", "surface", "m s$^{-1}$"),
    "v10": ("10 m meridional wind", "surface", "m s$^{-1}$"),
    "u850": ("850 hPa zonal wind", "atmosphere", "m s$^{-1}$"),
    "v850": ("850 hPa meridional wind", "atmosphere", "m s$^{-1}$"),
    "u500": ("500 hPa zonal wind", "atmosphere", "m s$^{-1}$"),
    "v500": ("500 hPa meridional wind", "atmosphere", "m s$^{-1}$"),
}


# =============================================================================== helpers
def _cbar(fig, cax, mappable, label, ticks=None, orientation="horizontal"):
    cb = fig.colorbar(mappable, cax=cax, orientation=orientation, ticks=ticks, spacing="uniform")
    if ticks is not None:
        cb.set_ticklabels(_fmt_ticks(ticks))
    cb.set_label(label, fontsize=6.5, labelpad=1.5)
    cb.ax.tick_params(labelsize=5.8, length=2, width=0.5, pad=1)
    cb.outline.set_linewidth(0.4)
    return cb


def _fmt_ticks(levels):
    return [f"{v:g}" for v in levels]


def representative_days(ev: EvaluationData) -> pd.DataFrame:
    """Test days chosen by percentiles of observed all-India (land-mean) rainfall.

    dry = closest to the 5th percentile, moderate = median, heavy = 95th
    percentile, extreme = the wettest day of the test period.
    """
    daily = var.all_india_daily(ev.obs)
    rows = []
    for name, q in (("Dry", 5), ("Moderate", 50), ("Heavy", 95)):
        target = np.percentile(daily, q)
        k = int(np.argmin(np.abs(daily - target)))
        rows.append({"category": name, "criterion": f"P{q} of all-India mean", "index": k})
    rows.append({"category": "Extreme", "criterion": "maximum of all-India mean", "index": int(np.argmax(daily))})
    df = pd.DataFrame(rows)
    df["date"] = [pd.Timestamp(ev.dates[k]).strftime("%Y-%m-%d") for k in df["index"]]
    df["all_india_mm"] = [float(daily[k]) for k in df["index"]]
    df["max_cell_mm"] = [float(ev.obs[k].max()) for k in df["index"]]
    return df


def _coarse_predictors(ev: EvaluationData, day_index: int) -> dict[str, np.ndarray]:
    """Physical-unit coarse predictors for one day (inverse of the training-season scaling)."""
    data = load_split(ev.prepared_dir, ev.split, mmap=True)
    x = np.asarray(data.X[day_index], dtype="float64")
    st = ev.static.stats
    out = {"tp": inverse_tp_transform(x[0], st.tp_divisor)}
    for i, v in enumerate(st.variables[1:], start=1):
        out[v] = x[i] * st.std[v] + st.mean[v]
    out["msl"] = out["msl"] / 100.0
    return out


def _map_rows(n_rows, n_cols, width=DOUBLE_COLUMN_IN, map_h=None, cbar_h=0.075, gap_above_cbar=0.06,
              gap_below_cbar=0.5, wspace=0.05, top_extra=0.0, left=0.05, right=0.99):
    """Figure with ``n_rows`` x ``n_cols`` map slots and a colour-bar row under each map row.

    Map row ``r`` is ``gs[4 * r, c]``; its colour bar is ``gs[4 * r + 2, c]``.
    """
    map_w = (width * (right - left)) / (n_cols + wspace * (n_cols - 1))
    map_h = map_h or map_w * 0.97
    heights = []
    for r in range(n_rows):
        heights += [map_h, gap_above_cbar, cbar_h, gap_below_cbar if r < n_rows - 1 else 0.3]
    top_margin = 0.22 + top_extra
    fig_h = sum(heights) + top_margin + 0.05
    fig = plt.figure(figsize=(width, fig_h))
    gs = GridSpec(4 * n_rows, n_cols, figure=fig, height_ratios=heights, left=left, right=right,
                  top=1 - top_margin / fig_h, bottom=0.05 / fig_h, hspace=0.0, wspace=wspace)
    return fig, gs


def _product_order(ev: EvaluationData, primary: str) -> list[str]:
    names = list(ev.preds)
    return [primary] + [n for n in names if n != primary]


# =============================================================================== Figure 1
def fig1_predictors(ev: EvaluationData, cfg: dict, day_index: int | None = None):
    """All coarse predictor channels for one day, plus the two static fine-grid inputs."""
    grid = mp.MapGrid.from_static(ev.static)
    if day_index is None:
        day_index = int(representative_days(ev).set_index("category").loc["Heavy", "index"])
    fields = _coarse_predictors(ev, day_index)
    latc, lonc = ev.static.lat_coarse, ev.static.lon_coarse
    date = pd.Timestamp(ev.dates[day_index])
    era_date = (date - pd.Timedelta(days=int(cfg["data"]["era5_lag_days"]))).strftime("%d %b %Y")

    wind_levels = {"u10": np.arange(-12, 13, 3), "v10": np.arange(-12, 13, 3), "u850": np.arange(-24, 25, 6),
                   "v850": np.arange(-16, 17, 4), "u500": np.arange(-20, 21, 5), "v500": np.arange(-16, 17, 4)}
    import cmocean

    specs = {
        "tp": (precip_cmap(), PRECIP_LEVELS[:-1], "max"),
        "t2m": (cmocean.cm.thermal, np.arange(-5, 40.1, 2.5), "both"),
        "msl": (cmocean.cm.haline, np.arange(994, 1014.1, 2), "both"),
    }
    for v, lv in wind_levels.items():
        specs[v] = (cmocean.cm.balance, lv, "both")

    order = ["tp", "t2m", "msl", "u10", "v10", "u850", "v850", "u500", "v500", "elev", "clim"]
    fig, gs = _map_rows(3, 4)
    for n, key in enumerate(order):
        r, c = divmod(n, 4)
        ax = mp.add_map_axes(fig, gs[4 * r, c], grid)
        if key in fields:
            name, group, unit = PREDICTOR_INFO[key]
            cmap, levels, extend = specs[key]
            cm, norm = discrete(cmap, list(levels), extend)
            mesh = mp.plot_field(ax, fields[key], latc, lonc, cm, norm)
            mp.decorate(ax, grid, land=False)
            title = f"{name} ({key})"
            res = "1°"
        elif key == "elev":
            group, unit, title, res = "static", "m", "Surface elevation", "0.25°"
            levels = [0, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000]
            cm, norm = discrete(elevation_cmap(), levels, "max")
            mesh = mp.plot_field(ax, np.where(grid.mask, ev.static.elevation_m, np.nan), grid.lat, grid.lon, cm, norm)
            mp.decorate(ax, grid)
        else:
            group, unit, title, res = "static", MM_DAY, f"{date.strftime('%B')} rainfall climatology", "0.25°"
            levels = CLIM_LEVELS
            cm, norm = discrete(precip_cmap(), levels, "max")
            clim = ev.static.clim_mm[int(ev.months[day_index])]
            mesh = mp.plot_field(ax, np.where(grid.mask, clim, np.nan), grid.lat, grid.lon, cm, norm)
            mp.decorate(ax, grid)
        mp.add_ticks(ax, left=c == 0, bottom=False)
        ax.set_title(title, fontsize=6.8, pad=2.5, loc="left", x=0.06)
        ax.add_patch(plt.Rectangle((0.0, 1.025), 0.04, 0.05, transform=ax.transAxes, color=GROUP_COLORS[group],
                                   clip_on=False))
        mp.corner_text(ax, res, "lower left", fontsize=5.6)
        panel_label(ax, LETTERS[n], x=-0.01, y=1.0)
        lv = [float(v) for v in levels]
        step = 4 if len(lv) > 14 else (2 if len(lv) > 7 else 1)
        _cbar(fig, fig.add_subplot(gs[4 * r + 2, c]), mesh, unit, ticks=lv[::step])

    # legend panel
    ax = fig.add_subplot(gs[8, 3])
    ax.axis("off")
    items = [("precipitation", "Precipitation predictor (1°)"), ("surface", "Surface predictors (1°)"),
             ("atmosphere", "Upper-air predictors (1°)"), ("static", "Static fusion inputs (0.25°)")]
    for i, (g, text) in enumerate(items):
        y = 0.92 - i * 0.15
        ax.add_patch(plt.Rectangle((0.02, y - 0.035), 0.07, 0.07, color=GROUP_COLORS[g], transform=ax.transAxes))
        ax.text(0.13, y, text, transform=ax.transAxes, va="center", fontsize=6.3)
    ax.text(0.02, 0.24, f"ERA5 daily means, {era_date}\n(paired with IMD rainfall of {date.strftime('%d %b %Y')})\n"
            "Climatology: IMD, training seasons\nElevation: ETOPO 2022, cell means",
            transform=ax.transAxes, va="top", fontsize=5.8, color="#4d4d4d", linespacing=1.35)
    return fig


# =============================================================================== Figure 2
def fig2_architecture(ev: EvaluationData, cfg: dict):
    """Schematic of the implemented network, with thumbnails of real fields."""
    import torch
    import torch.nn.functional as F

    from monsoonscale.models.ynet import model_from_checkpoint
    from monsoonscale.visualization.architecture import draw_ynet_architecture

    primary = cfg["primary_model"]
    ckpt = Path(cfg["paths"]["checkpoint_dir"]) / cfg["models"][primary]
    model, meta = model_from_checkpoint(ckpt, scale=int(cfg["data"]["scale_factor"]))
    k = int(representative_days(ev).set_index("category").loc["Heavy", "index"])
    data = load_split(ev.prepared_dir, ev.split, mmap=True)
    x = np.asarray(data.X[k])
    mask = ev.mask
    tp_up = F.interpolate(torch.from_numpy(x[None, 0:1]), scale_factor=model.scale, mode="bilinear",
                          align_corners=False)[0, 0].numpy()
    thumbs = {
        "inputs": [x[i] for i in (0, 1, 2, 5)],
        "tp_up": np.where(mask, tp_up, np.nan),
        "elevation": np.where(mask, ev.static.elev_norm, np.nan),
        "climatology": np.where(mask, ev.static.clim_norm[int(ev.months[k])], np.nan),
        "output": ev.to_map(ev.preds[primary][k]),
    }
    names = [cfg["data"]["variables"][c] for c in meta["in_vars"]]
    return draw_ynet_architecture(model, thumbs, names, coarse_shape=x.shape[1:], fine_shape=mask.shape)


# =============================================================================== Figure 3
def fig3_samples(ev: EvaluationData, cfg: dict):
    """Coarse input, interpolation, model and observation for four rainfall regimes."""
    grid = mp.MapGrid.from_static(ev.static)
    primary = cfg["primary_model"]
    baseline = "ERA5_1deg_bilinear"
    days = representative_days(ev)
    data = load_split(ev.prepared_dir, ev.split, mmap=True)

    cm_p, norm_p = discrete(precip_cmap(), PRECIP_LEVELS, "max")
    err_levels = [-100, -50, -25, -10, -5, 5, 10, 25, 50, 100]
    cm_e, norm_e = discrete(diverging_wet_dry(), err_levels, "both")

    cols = ["ERA5 1° (input)", "Bilinear to 0.25°", ev.label(primary), "IMD 0.25° (observed)",
            f"{ev.label(primary)} − IMD"]
    fig = plt.figure(figsize=(DOUBLE_COLUMN_IN, 6.55))
    gs = GridSpec(5, 5, figure=fig, height_ratios=[1, 1, 1, 1, 0.075], left=0.085, right=0.995, top=0.955,
                  bottom=0.065, hspace=0.08, wspace=0.04)
    for r, row in days.iterrows():
        k = int(row["index"])
        coarse = inverse_tp_transform(np.asarray(data.X[k, 0], dtype="float64"), ev.static.stats.tp_divisor)
        panels = [
            (coarse, ev.static.lat_coarse, ev.static.lon_coarse, cm_p, norm_p, False),
            (ev.to_map(ev.preds[baseline][k]), grid.lat, grid.lon, cm_p, norm_p, True),
            (ev.to_map(ev.preds[primary][k]), grid.lat, grid.lon, cm_p, norm_p, True),
            (ev.to_map(ev.obs[k]), grid.lat, grid.lon, cm_p, norm_p, True),
            (ev.to_map(ev.preds[primary][k] - ev.obs[k]), grid.lat, grid.lon, cm_e, norm_e, True),
        ]
        for c, (field, la, lo, cm, norm, fine) in enumerate(panels):
            ax = mp.add_map_axes(fig, gs[r, c], grid)
            mesh = mp.plot_field(ax, field, la, lo, cm, norm)
            mp.decorate(ax, grid, land=not fine or True)
            mp.add_ticks(ax, left=False, bottom=False)
            if r == 0:
                ax.set_title(cols[c], fontsize=6.8, pad=3)
            if c == 0:
                ax.text(-0.07, 0.5, f"{row['category']}\n{row['date']}\nall-India {row['all_india_mm']:.1f} {MM_DAY}",
                        transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=6.4,
                        linespacing=1.3)
            if c in (1, 2):
                p = ev.preds[baseline if c == 1 else primary][k]
                r_ = mt.pattern_correlation(p, ev.obs[k])
                rm = float(np.sqrt(((p - ev.obs[k]) ** 2).mean()))
                mp.corner_text(ax, f"r = {r_:.2f}\nRMSE {rm:.1f}", fontsize=5.4)
            if c == 3:
                mp.corner_text(ax, f"max {ev.obs[k].max():.0f}", fontsize=5.4)
            panel_label(ax, LETTERS[r * 5 + c], x=0.0, y=1.0, fontsize=7.5)
            if c == 3:
                mesh_p = mesh
            if c == 4:
                mesh_e = mesh
    _cbar(fig, fig.add_subplot(gs[4, 0:4]), mesh_p, f"Daily rainfall ({MM_DAY})", ticks=PRECIP_LEVELS)
    _cbar(fig, fig.add_subplot(gs[4, 4]), mesh_e, f"Error ({MM_DAY})", ticks=[-100, -25, -5, 5, 25, 100])
    return fig, days


# =============================================================================== Figure 4
def fig4_errors(ev: EvaluationData, cfg: dict):
    """Spatial RMSE and bias for each product, the RMSE change, and regional summaries."""
    grid = mp.MapGrid.from_static(ev.static)
    primary = cfg["primary_model"]
    prods = ["ERA5_1deg_bilinear", "ynet_tp", primary]
    rmse = {n: mt.rmse_map(ev.preds[n], ev.obs) for n in prods}
    bias = {n: mt.bias_map(ev.preds[n], ev.obs) for n in prods}

    rmse_levels = [0, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40]
    bias_levels = [-6, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 6]
    diff_levels = [-12, -6, -4, -2, -1, 1, 2, 4, 6, 12]
    cm_r, n_r = discrete(error_cmap(), rmse_levels, "max")
    cm_b, n_b = discrete(diverging_wet_dry(), bias_levels, "both")
    cm_d, n_d = discrete("PuOr", diff_levels, "both")

    fig = plt.figure(figsize=(DOUBLE_COLUMN_IN, 7.6))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[2.45, 1.0], left=0.055, right=0.99, top=0.965,
                     bottom=0.06, hspace=0.15)
    gm = GridSpecFromSubplotSpec(6, 4, outer[0], height_ratios=[1, 0.055, 0.2, 1, 0.1, 0.055], hspace=0.12,
                                 wspace=0.05)
    regions = partition_regions(ANALYSIS_REGIONS, ev.static.lat, ev.static.lon, ev.mask, ev.static.elevation_m)

    for c, n in enumerate(prods):
        for r, (vals, cm, norm) in enumerate(((rmse[n], cm_r, n_r), (bias[n], cm_b, n_b))):
            ax = mp.add_map_axes(fig, gm[3 * r, c], grid)
            mesh = mp.plot_field(ax, ev.to_map(vals), grid.lat, grid.lon, cm, norm)
            mp.decorate(ax, grid)
            mp.add_ticks(ax, left=c == 0, bottom=r == 1)
            if r == 0:
                ax.set_title(ev.label(n), fontsize=7, pad=3)
                mp.corner_text(ax, f"mean {vals.mean():.2f}")
                mesh_r = mesh
            else:
                mp.corner_text(ax, f"mean {vals.mean():+.2f}\nmean |bias| {np.abs(vals).mean():.2f}")
                mesh_b = mesh
            panel_label(ax, LETTERS[r * 4 + c], x=0.0, y=1.0)
    # RMSE change
    ax = mp.add_map_axes(fig, gm[0, 3], grid)
    d = rmse[primary] - rmse["ERA5_1deg_bilinear"]
    mesh_d = mp.plot_field(ax, ev.to_map(d), grid.lat, grid.lon, cm_d, n_d)
    mp.decorate(ax, grid)
    mp.add_ticks(ax, left=False, bottom=False)
    ax.set_title("RMSE change vs bilinear", fontsize=7, pad=3)
    mp.corner_text(ax, f"mean {d.mean():+.2f}\nlower at {100 * (d < 0).mean():.0f}% of cells")
    panel_label(ax, "d", x=0.0, y=1.0)
    # region map
    ax = mp.add_map_axes(fig, gm[3, 3], grid)
    names = list(regions)
    region_cmap = plt.get_cmap("tab10") if len(names) <= 10 else plt.get_cmap("tab20")
    reg_colors = {nm: region_cmap(i) for i, nm in enumerate(names)}
    rid = np.full(ev.mask.shape, np.nan)
    for i, nm in enumerate(names):
        rid[regions[nm]] = i
    from matplotlib.colors import BoundaryNorm, ListedColormap

    rc = ListedColormap([reg_colors[nm] for nm in names])
    mp.plot_field(ax, rid, grid.lat, grid.lon, rc, BoundaryNorm(np.arange(len(names) + 1) - 0.5, len(names)))
    mp.decorate(ax, grid)
    mp.add_ticks(ax, left=False, bottom=True)
    ax.set_title("Analysis regions (approximate)", fontsize=7, pad=3)
    panel_label(ax, "h", x=0.0, y=1.0)

    _cbar(fig, fig.add_subplot(gm[1, 0:3]), mesh_r, f"RMSE ({MM_DAY})", ticks=rmse_levels)
    _cbar(fig, fig.add_subplot(gm[5, 0:3]), mesh_b, f"Bias in mean rainfall ({MM_DAY})", ticks=bias_levels)
    _cbar(fig, fig.add_subplot(gm[1, 3]), mesh_d, f"ΔRMSE ({MM_DAY})", ticks=[-12, -4, -1, 1, 4, 12])

    # regional bars
    gb = GridSpecFromSubplotSpec(1, 2, outer[1], wspace=0.08, width_ratios=[1, 1])
    all_prods = _product_order(ev, primary)[::-1]
    width = 0.8 / len(all_prods)
    for j, (metric, label) in enumerate((("RMSE", f"RMSE ({MM_DAY})"), ("mean_bias", f"Mean bias ({MM_DAY})"))):
        ax = fig.add_subplot(gb[0, j])
        y = np.arange(len(names))
        for i, n in enumerate(all_prods):
            sel_vals = []
            for nm in names:
                s = regions[nm][ev.mask]
                p, o = ev.preds[n][:, s], ev.obs[:, s]
                sel_vals.append(mt.rmse_map(p, o).mean() if metric == "RMSE" else mt.bias_map(p, o).mean())
            ax.barh(y + (i - (len(all_prods) - 1) / 2) * width, sel_vals, height=width, color=PRODUCT_COLORS[n],
                    label=ev.label(n), edgecolor="none")
        ax.set_yticks(y)
        if j == 0:
            ax.set_yticklabels([f"{nm} ({int(regions[nm].sum())})" for nm in names], fontsize=6)
            for t, nm in zip(ax.get_yticklabels(), names):
                t.set_color(reg_colors[nm])
        else:
            ax.set_yticklabels([])
            ax.axvline(0, color="#333333", lw=0.6)
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        panel_label(ax, "ij"[j], x=-0.01 if j else -0.46, y=1.0)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="lower right", fontsize=5.8, handlelength=1.2)
    return fig


# =============================================================================== Figure 5
def fig5_extremes(ev: EvaluationData, cfg: dict, thresholds: dict | None = None):
    """Seasonal extreme-precipitation indices and their ratio to IMD."""
    grid = mp.MapGrid.from_static(ev.static)
    primary = cfg["primary_model"]
    thresholds = thresholds or reference_thresholds(cfg, ev.static)
    wet = float(cfg["indices"]["wet_day_threshold_mm"])
    heavy = float(cfg["indices"]["heavy_rain_threshold_mm"])
    products = {"IMD": ev.obs, **ev.preds}
    idx = {n: ix.compute_indices(r, ev.years, thresholds, wet, heavy) for n, r in products.items()}

    rows = ["IMD", primary, "ERA5_1deg_bilinear"]
    cols = [("R95pTOT", "R95pTOT (mm season$^{-1}$)", [0, 25, 50, 100, 150, 200, 300, 400, 600, 800]),
            ("R99pTOT", "R99pTOT (mm season$^{-1}$)", [0, 5, 10, 25, 50, 75, 100, 150, 250, 400]),
            ("Rx1day", "Rx1day (mm)", [0, 20, 30, 40, 50, 60, 80, 100, 150, 200]),
            ("Rx5day", "Rx5day (mm)", [0, 40, 60, 80, 100, 125, 150, 200, 300, 450])]

    fig = plt.figure(figsize=(DOUBLE_COLUMN_IN, 8.4))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[3.2, 1.0], left=0.06, right=0.99, top=0.97, bottom=0.055,
                     hspace=0.16)
    gm = GridSpecFromSubplotSpec(4, 4, outer[0], height_ratios=[1, 1, 1, 0.06], hspace=0.1, wspace=0.05)
    for c, (key, label, levels) in enumerate(cols):
        cm, norm = discrete(precip_cmap(), levels, "max")
        for r, n in enumerate(rows):
            ax = mp.add_map_axes(fig, gm[r, c], grid)
            vals = idx[n][key]
            mesh = mp.plot_field(ax, ev.to_map(vals), grid.lat, grid.lon, cm, norm)
            mp.decorate(ax, grid)
            mp.add_ticks(ax, left=False, bottom=False)
            if r == 0:
                ax.set_title(label.split(" (")[0], fontsize=7.2, pad=3)
                mp.corner_text(ax, f"mean {np.nanmean(vals):.0f}")
            else:
                pc = mt.pattern_correlation(vals, idx["IMD"][key])
                mp.corner_text(ax, f"mean {np.nanmean(vals):.0f}\nr = {pc:.2f}")
            if c == 0:
                ax.text(-0.06, 0.5, ev.label(n) if n != "IMD" else "IMD (observed)", transform=ax.transAxes,
                        rotation=90, ha="right", va="center", fontsize=6.8)
            panel_label(ax, LETTERS[r * 4 + c], x=0.0, y=1.0)
        _cbar(fig, fig.add_subplot(gm[3, c]), mesh, label, ticks=levels[::2] if len(levels) > 8 else levels)

    # ratio-to-IMD summary
    ax = fig.add_subplot(outer[1])
    keys = ["seasonal_total", "wet_day_frequency", "R20mm", "CDD", "CWD", "Rx1day", "Rx5day", "R95pTOT", "R99pTOT"]
    labels = ["JJAS total", "Wet-day\nfrequency", "R20mm", "CDD", "CWD", "Rx1day", "Rx5day", "R95pTOT", "R99pTOT"]
    prods = _product_order(ev, primary)
    width = 0.8 / len(prods)
    x = np.arange(len(keys))
    for i, n in enumerate(prods):
        ratio = [np.nanmean(idx[n][k]) / np.nanmean(idx["IMD"][k]) for k in keys]
        ax.bar(x + (i - (len(prods) - 1) / 2) * width, ratio, width=width, color=PRODUCT_COLORS[n],
               label=ev.label(n), edgecolor="none")
    ax.axhline(1, color="#1a1a1a", lw=0.8)
    ax.set_yscale("log")
    ax.set_yticks([0.05, 0.1, 0.25, 0.5, 1, 2, 4])
    ax.set_yticklabels(["0.05", "0.1", "0.25", "0.5", "1", "2", "4"])
    ax.set_ylim(0.03, 6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.3)
    ax.set_ylabel("Land-mean index / IMD")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(ncol=2, loc="upper right", fontsize=6.2, handlelength=1.2, columnspacing=1.0)
    panel_label(ax, "m", x=-0.03, y=1.0)
    p95 = np.nanmean(thresholds[95.0])
    p99 = np.nanmean(thresholds[99.0])
    ax.set_title(f"Land-mean seasonal indices relative to IMD.  RxxpTOT thresholds: per-cell IMD wet-day "
                 f"(≥ {wet:g} mm) P95 / P99 of the training seasons (land means {p95:.0f} / {p99:.0f} mm)",
                 fontsize=6.2, loc="left", color="#333333")
    return fig, idx


# =============================================================================== Figure 6
def fig6_variability(ev: EvaluationData, cfg: dict):
    """Seasonal cycle, interannual variability and wet/dry monsoon composites."""
    grid = mp.MapGrid.from_static(ev.static)
    primary = cfg["primary_model"]
    prods = _product_order(ev, primary)
    products = {"IMD": ev.obs, **ev.preds}
    uy = np.unique(ev.years)

    fig = plt.figure(figsize=(DOUBLE_COLUMN_IN, 7.4))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.75], left=0.1, right=0.99, top=0.965, bottom=0.05,
                     hspace=0.36)
    top = GridSpecFromSubplotSpec(1, 3, outer[0], width_ratios=[1.0, 1.5, 0.95], wspace=0.42)
    shown = ["IMD", primary, "ERA5_1deg_bilinear"]

    # (a) mean seasonal cycle
    ax = fig.add_subplot(top[0])
    t = pd.date_range("2001-06-01", periods=int(cfg["data"]["season_days"]), freq="D")
    for n in ["IMD"] + prods:
        cyc = var.mean_annual_cycle(products[n], ev.years)
        smooth = pd.Series(cyc).rolling(7, center=True, min_periods=1).mean().values
        ax.plot(t, smooth, color=PRODUCT_COLORS[n], **PRODUCT_STYLES[n])
    ax.set_ylabel(f"All-India rainfall ({MM_DAY})")
    ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator())
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b"))
    ax.set_title("Mean seasonal cycle (7-day mean)", fontsize=7, loc="left")
    ax.grid(axis="y")
    panel_label(ax, "a", x=-0.22)

    # (b) interannual all-India JJAS totals
    ax = fig.add_subplot(top[1])
    obs_tot = var.seasonal_totals(ev.obs, ev.years)
    corr = {n: np.corrcoef(var.seasonal_totals(products[n], ev.years), obs_tot)[0, 1] for n in prods}
    for n in shown:
        tot = var.seasonal_totals(products[n], ev.years)
        ax.plot(uy, tot, color=PRODUCT_COLORS[n], marker="o", ms=2.0 if n != "IMD" else 2.6,
                **{k: v for k, v in PRODUCT_STYLES[n].items() if k != "ls"}, ls="-")
    ax.set_ylabel("All-India JJAS total (mm)")
    ax.set_title("Interannual variability, 40 test seasons", fontsize=7, loc="left")
    ax.grid(axis="y")
    ax.text(0.99, 0.03, "\n".join(f"r({SHORT_LABELS.get(n, n).replace(chr(10), ' ')}, IMD) = {corr[n]:.2f}"
                                  for n in prods), transform=ax.transAxes, ha="right", va="bottom", fontsize=5.4,
            color="#333333", bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.5})
    panel_label(ax, "b", x=-0.13)

    # (c) regional interannual correlation
    ax = fig.add_subplot(top[2])
    regions = partition_regions(ANALYSIS_REGIONS, ev.static.lat, ev.static.lon, ev.mask, ev.static.elevation_m)
    names = [n for n in regions if regions[n].sum() >= 100]
    short = {"Himalaya": "Himalaya", "Northeast": "Northeast", "West coast": "West coast",
             "Core monsoon": "CMZ box", "South peninsula": "S. peninsula", "North & northwest": "N & NW"}
    y = np.arange(len(names))
    width = 0.8 / len(prods)
    for i, n in enumerate(prods):
        rs = []
        for nm in names:
            sel = regions[nm][ev.mask]
            rs.append(np.corrcoef(var.seasonal_totals(ev.preds[n][:, sel], ev.years),
                                  var.seasonal_totals(ev.obs[:, sel], ev.years))[0, 1])
        ax.barh(y + (i - (len(prods) - 1) / 2) * width, rs, height=width, color=PRODUCT_COLORS[n], edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels([next((v for k, v in short.items() if nm.startswith(k)), nm) for nm in names], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("r of regional JJAS totals")
    ax.set_title("Regional interannual skill", fontsize=7, loc="left")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    panel_label(ax, "c", x=-0.33)

    handles = [Line2D([], [], color=PRODUCT_COLORS[n], **{k: v for k, v in PRODUCT_STYLES[n].items() if k != "zorder"})
               for n in ["IMD"] + prods]
    fig.legend(handles, ["IMD (observed)"] + [ev.label(n) for n in prods], loc="center", ncol=5, fontsize=6.3,
               bbox_to_anchor=(0.55, 0.6), handlelength=2.0, columnspacing=1.6)

    # (d-i) wet and dry monsoon composites
    _, wet_years, dry_years = var.wet_dry_seasons(ev.obs, ev.years, 1.0)
    show = ["IMD", primary, "ERA5_1deg_bilinear"]
    levels = [-300, -200, -150, -100, -50, -25, 25, 50, 100, 150, 200, 300]
    cm, norm = discrete(diverging_wet_dry(), levels, "both")
    gm = GridSpecFromSubplotSpec(3, 3, outer[1], height_ratios=[1, 1, 0.07], hspace=0.12, wspace=0.03)
    for r, (label, sel) in enumerate((("Wet", wet_years), ("Dry", dry_years))):
        ref = var.seasonal_anomaly_composite(ev.obs, ev.years, sel)
        for c, n in enumerate(show):
            ax = mp.add_map_axes(fig, gm[r, c], grid)
            comp = var.seasonal_anomaly_composite(products[n], ev.years, sel)
            mesh = mp.plot_field(ax, ev.to_map(comp), grid.lat, grid.lon, cm, norm)
            mp.decorate(ax, grid)
            mp.add_ticks(ax, left=c == 0, bottom=r == 1)
            if r == 0:
                ax.set_title("IMD (observed)" if n == "IMD" else ev.label(n), fontsize=7, pad=3)
            if c == 0:
                yrs = ", ".join(str(y) for y in sel)
                ax.text(-0.3, 0.5, f"{label} monsoons ({len(sel)} seasons)\n{yrs}", transform=ax.transAxes,
                        rotation=90, ha="center", va="center", fontsize=5.8)
            if n != "IMD":
                mp.corner_text(ax, f"r = {mt.pattern_correlation(comp, ref):.2f}")
            panel_label(ax, LETTERS[3 + r * 3 + c], x=0.0, y=1.0)
    _cbar(fig, fig.add_subplot(gm[2, :]), mesh,
          "JJAS rainfall anomaly (mm), composite of seasons with all-India total beyond ±1 SD", ticks=levels)
    return fig


# =============================================================================== Figure 7
def fig7_distributions(ev: EvaluationData, cfg: dict):
    """Intensity distribution, quantiles, conditional bias and exceedance frequency."""
    primary = cfg["primary_model"]
    prods = _product_order(ev, primary)
    products = {"IMD": ev.obs, **ev.preds}

    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE_COLUMN_IN, 2.6),
                             gridspec_kw={"wspace": 0.45, "left": 0.065, "right": 0.99, "top": 0.9,
                                          "bottom": 0.29})
    bins = np.concatenate([[0, 0.1, 0.5], np.logspace(0, np.log10(500), 40)])
    centers = np.sqrt(bins[1:] * np.maximum(bins[:-1], 0.05))

    ax = axes[0]
    for n in ["IMD"] + prods:
        h, _ = np.histogram(products[n].ravel(), bins=bins, density=True)
        ax.plot(centers, h, color=PRODUCT_COLORS[n], **PRODUCT_STYLES[n],
                label="IMD (observed)" if n == "IMD" else ev.label(n))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 500)
    ax.set_xlabel(f"Daily rainfall ({MM_DAY})")
    ax.set_ylabel("Probability density")
    ax.set_title("Intensity distribution", fontsize=7, loc="left")
    panel_label(ax, "a", x=-0.18)

    ax = axes[1]
    qs = np.concatenate([np.linspace(50, 99, 50), np.linspace(99.1, 99.99, 30)])
    oq = np.percentile(ev.obs, qs)
    for n in prods:
        pq = np.percentile(ev.preds[n], qs)
        ax.plot(oq, pq, color=PRODUCT_COLORS[n], **PRODUCT_STYLES[n])
    lim = [0, oq.max() * 1.05]
    ax.plot(lim, lim, color="#1a1a1a", lw=0.7, ls="-")
    for q in (95, 99, 99.9):
        v = np.percentile(ev.obs, q)
        ax.axvline(v, color="#bfbfbf", lw=0.5, zorder=0)
        ax.text(v, lim[1] * 0.98, f"P{q:g}", fontsize=5.2, color="#7f7f7f", ha="right", va="top", rotation=90)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(f"IMD quantile ({MM_DAY})")
    ax.set_ylabel(f"Product quantile ({MM_DAY})")
    ax.set_title("Quantile–quantile (P50–P99.99)", fontsize=7, loc="left")
    panel_label(ax, "b", x=-0.18)

    ax = axes[2]
    edges = [0, 1, 10, 25, 50, 100]
    labels = ["<1", "1–10", "10–25", "25–50", "50–100", ">100"]
    width = 0.8 / len(prods)
    x = np.arange(len(edges))
    for i, n in enumerate(prods):
        ce = mt.conditional_errors(ev.preds[n], ev.obs, edges)
        ax.bar(x + (i - (len(prods) - 1) / 2) * width, ce["bias"], width=width, color=PRODUCT_COLORS[n],
               edgecolor="none")
    ax.axhline(0, color="#1a1a1a", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=5.6, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlabel(f"Observed class ({MM_DAY})", labelpad=1)
    ax.set_ylabel(f"Mean error ({MM_DAY})")
    ax.set_title("Bias by observed intensity", fontsize=7, loc="left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    panel_label(ax, "c", x=-0.18)

    ax = axes[3]
    thr = np.array([0.1, 1, 2.5, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300])
    for n in ["IMD"] + prods:
        f = [(products[n] >= t).mean() for t in thr]
        ax.plot(thr, f, color=PRODUCT_COLORS[n], marker="o", ms=1.6, **PRODUCT_STYLES[n])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"Threshold ({MM_DAY})")
    ax.set_ylabel("Fraction of cell-days ≥ threshold")
    ax.set_title("Exceedance frequency", fontsize=7, loc="left")
    ax.grid(which="major")
    panel_label(ax, "d", x=-0.18)

    handles = [Line2D([], [], color=PRODUCT_COLORS[n], **{k: v for k, v in PRODUCT_STYLES[n].items() if k != "zorder"})
               for n in ["IMD"] + prods]
    fig.legend(handles, ["IMD (observed)"] + [ev.label(n) for n in prods], loc="lower center", ncol=5,
               fontsize=6.3, bbox_to_anchor=(0.5, 0.0), handlelength=2.0, columnspacing=1.6)
    return fig


# =============================================================================== Figure 8
def fig8_spatial_structure(ev: EvaluationData, cfg: dict, thresholds: dict | None = None, n_cells: int = 1200):
    """Power spectra, correlation decay, extreme co-occurrence and daily pattern correlation."""
    primary = cfg["primary_model"]
    prods = _product_order(ev, primary)
    products = {"IMD": ev.obs, **ev.preds}
    thresholds = thresholds or reference_thresholds(cfg, ev.static)
    rows, cols = sp.largest_full_rectangle(ev.mask)
    lat_box = ev.static.lat[rows]
    lon_box = ev.static.lon[cols]
    dx_km = 0.25 * 111.2 * np.cos(np.deg2rad(lat_box.mean())) ** 0.5   # geometric mean of dy and dx

    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE_COLUMN_IN, 2.7),
                             gridspec_kw={"wspace": 0.45, "left": 0.065, "right": 0.99, "top": 0.9,
                                          "bottom": 0.3})
    ax = axes[0]
    sub_idx = np.where(ev.mask[rows, cols].ravel())[0]
    land_index = np.full(ev.mask.shape, -1)
    land_index[ev.mask] = np.arange(ev.mask.sum())
    box_cells = land_index[rows, cols]
    wet_days = var.all_india_daily(ev.obs) >= 1.0
    for n in ["IMD"] + prods:
        fields = products[n][wet_days][:, box_cells.ravel()[sub_idx]].reshape(-1, *box_cells.shape)
        wl, pw = sp.radial_power_spectrum(fields.astype("float64"), dx_km)
        ax.loglog(wl, pw, color=PRODUCT_COLORS[n], **PRODUCT_STYLES[n])
    ax.invert_xaxis()
    ticks = [1000, 500, 200, 100, 60]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Wavelength (km)")
    ax.set_ylabel("Power (mm$^2$ day$^{-2}$)")
    ax.set_title("Radial power spectrum", fontsize=7, loc="left")
    ax.text(0.03, 0.04, f"{lat_box[0]:.1f}–{lat_box[-1]:.1f}°N, {lon_box[0]:.1f}–{lon_box[-1]:.1f}°E\n"
            f"{box_cells.shape[0]}×{box_cells.shape[1]} land cells", transform=ax.transAxes, fontsize=5.2,
            color="#4d4d4d")
    panel_label(ax, "a", x=-0.2)

    cells = sp.sample_cells(n_cells, ev.obs.shape[1], seed=int(cfg["runtime"]["seed"]))
    lat_c, lon_c = ev.cell_lat, ev.cell_lon
    dist_bins = np.arange(0, 1601, 50.0)
    mid = 0.5 * (dist_bins[1:] + dist_bins[:-1])
    ax = axes[1]
    for n in ["IMD"] + prods:
        ax.plot(mid, sp.correlation_vs_distance(products[n], lat_c, lon_c, cells, dist_bins),
                color=PRODUCT_COLORS[n], **PRODUCT_STYLES[n])
    ax.set_xlabel("Separation (km)")
    ax.set_ylabel("Correlation of daily rainfall")
    ax.set_title("Correlation vs distance", fontsize=7, loc="left")
    ax.set_ylim(0, 1)
    ax.grid()
    panel_label(ax, "b", x=-0.2)

    ax = axes[2]
    for n in ["IMD"] + prods:
        ax.plot(mid, sp.extreme_cooccurrence_vs_distance(products[n], thresholds[95.0], lat_c, lon_c, cells,
                                                         dist_bins), color=PRODUCT_COLORS[n], **PRODUCT_STYLES[n])
    ax.set_xlabel("Separation (km)")
    ax.set_ylabel("P(joint exceedance | one exceeds)")
    ax.set_title("Extreme co-occurrence (> P95)", fontsize=7, loc="left")
    ax.set_ylim(0, None)
    ax.grid()
    panel_label(ax, "c", x=-0.2)

    ax = axes[3]
    data = [mt.daily_pattern_correlation(ev.preds[n], ev.obs) for n in prods]
    data = [d[np.isfinite(d)] for d in data]
    parts = ax.violinplot(data, positions=np.arange(len(prods)), showmedians=True, showextrema=False, widths=0.75)
    for body, n in zip(parts["bodies"], prods):
        body.set_facecolor(PRODUCT_COLORS[n])
        body.set_edgecolor("none")
        body.set_alpha(0.8)
    parts["cmedians"].set_color("#1a1a1a")
    parts["cmedians"].set_linewidth(0.8)
    ax.set_xticks(np.arange(len(prods)))
    ax.set_xticklabels([SHORT_LABELS.get(n, n) for n in prods], fontsize=5.4)
    ax.set_ylabel("Daily pattern correlation")
    ax.set_title("Daily spatial pattern skill", fontsize=7, loc="left")
    ax.set_ylim(-0.2, 1)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    panel_label(ax, "d", x=-0.2)

    handles = [Line2D([], [], color=PRODUCT_COLORS[n], **{k: v for k, v in PRODUCT_STYLES[n].items() if k != "zorder"})
               for n in ["IMD"] + prods]
    fig.legend(handles, ["IMD (observed)"] + [ev.label(n) for n in prods], loc="lower center", ncol=5,
               fontsize=6.3, bbox_to_anchor=(0.5, 0.0), handlelength=2.0, columnspacing=1.6)
    return fig


# =============================================================================== overview
def hero_comparison(ev: EvaluationData, cfg: dict, category: str = "Heavy", width: float = DOUBLE_COLUMN_IN):
    """Four-panel overview: ERA5 1°, bilinear, model, IMD for one representative day."""
    grid = mp.MapGrid.from_static(ev.static)
    primary = cfg["primary_model"]
    row = representative_days(ev).set_index("category").loc[category]
    k = int(row["index"])
    data = load_split(ev.prepared_dir, ev.split, mmap=True)
    coarse = inverse_tp_transform(np.asarray(data.X[k, 0], dtype="float64"), ev.static.stats.tp_divisor)
    cm, norm = discrete(precip_cmap(), PRECIP_LEVELS, "max")
    fig = plt.figure(figsize=(width, width * 0.3))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 0.06], left=0.01, right=0.99, top=0.9, bottom=0.12,
                  wspace=0.03, hspace=0.12)
    panels = [("ERA5 reanalysis, 1°", coarse, ev.static.lat_coarse, ev.static.lon_coarse),
              ("Bilinear interpolation, 0.25°", ev.to_map(ev.preds["ERA5_1deg_bilinear"][k]), grid.lat, grid.lon),
              (f"{ev.label(primary)}, 0.25°", ev.to_map(ev.preds[primary][k]), grid.lat, grid.lon),
              ("IMD gauge-based analysis, 0.25°", ev.to_map(ev.obs[k]), grid.lat, grid.lon)]
    for c, (title, field, la, lo) in enumerate(panels):
        ax = mp.add_map_axes(fig, gs[0, c], grid)
        mesh = mp.plot_field(ax, field, la, lo, cm, norm)
        mp.decorate(ax, grid)
        ax.set_title(title, fontsize=7.2, pad=3)
    _cbar(fig, fig.add_subplot(gs[1, 1:3]), mesh, f"Daily rainfall, {row['date']} ({MM_DAY})",
          ticks=PRECIP_LEVELS)
    return fig


# =============================================================================== driver
def make_all_figures(ev: EvaluationData, cfg: dict, only: list[str] | None = None) -> dict[str, dict]:
    """Render and save every figure; returns the saved paths per figure."""
    apply_style()
    fcfg = cfg.get("figures", {})
    out_dir = Path(cfg["paths"]["figures_dir"])
    save = lambda fig, name: save_figure(fig, name, out_dir, fcfg.get("formats", ("pdf", "png")),  # noqa: E731
                                         int(fcfg.get("dpi", 300)), int(fcfg.get("web_width_px", 1600)))
    thresholds = reference_thresholds(cfg, ev.static)
    jobs = {
        "fig01_predictors": lambda: fig1_predictors(ev, cfg),
        "fig02_architecture": lambda: fig2_architecture(ev, cfg),
        "fig03_samples": lambda: fig3_samples(ev, cfg)[0],
        "fig04_rmse_bias": lambda: fig4_errors(ev, cfg),
        "fig05_extremes": lambda: fig5_extremes(ev, cfg, thresholds)[0],
        "fig06_variability": lambda: fig6_variability(ev, cfg),
        "fig07_distributions": lambda: fig7_distributions(ev, cfg),
        "fig08_spatial_structure": lambda: fig8_spatial_structure(ev, cfg, thresholds),
        "overview_comparison": lambda: hero_comparison(ev, cfg),
    }
    saved = {}
    for name, job in jobs.items():
        if only and name not in only:
            continue
        log.info("rendering %s", name)
        saved[name] = save(job(), name)
    days = representative_days(ev)
    days.to_csv(Path(cfg["paths"]["results_dir"]) / f"representative_days_{ev.split}.csv", index=False)
    return saved
