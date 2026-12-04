"""End-to-end evaluation on a held-out split.

``run_evaluation`` produces predictions for every configured model and
baseline (cached as land-only arrays in ``outputs/predictions``), then writes:

* ``results/benchmark_<split>.csv`` - the original benchmark table;
* ``results/benchmark_<split>_with_reference.csv`` - the same, preceded by the
  values reported by Chandel et al. (2025);
* ``results/extended_metrics_<split>.csv`` - correlations, indices, variability;
* ``results/regional_metrics_<split>.csv`` - errors by approximate region;
* ``results/intensity_metrics_<split>.csv`` - errors by observed intensity class;
* ``results/evaluation_metadata_<split>.json`` - checkpoints, counts, thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from monsoonscale.data.dataset import StaticFields, load_split, load_static
from monsoonscale.evaluation import benchmark as bm
from monsoonscale.evaluation import indices as ix
from monsoonscale.evaluation import metrics as mt
from monsoonscale.evaluation.inference import interpolate_coarse_precip, predict
from monsoonscale.evaluation.regions import box_mask, partition_regions
from monsoonscale.evaluation.variability import active_break_days
from monsoonscale.models.ynet import model_from_checkpoint
from monsoonscale.utils.device import select_device
from monsoonscale.utils.io import save_json
from monsoonscale.utils.logging import get_logger

log = get_logger(__name__)

INTENSITY_BINS_MM = [0.0, 1.0, 10.0, 25.0, 50.0, 100.0]

# Approximate analysis regions, assigned in this order (first match wins).
ANALYSIS_REGIONS = [
    {"name": "Himalaya & hills (>1500 m)", "min_elevation_m": 1500},
    {"name": "Northeast (lon ≥ 89°E)", "lon": [89.0, 102.0]},
    {"name": "West coast & Ghats (8–21°N, ≤76°E)", "lat": [8.0, 21.0], "lon": [65.0, 76.0]},
    {"name": "Core monsoon zone box", "lat": [18.0, 28.0], "lon": [65.0, 88.0]},
    {"name": "South peninsula (<18°N)", "lat": [5.0, 18.0], "lon": [65.0, 89.0]},
    {"name": "North & northwest (>28°N)", "lat": [28.0, 40.0], "lon": [65.0, 89.0]},
]


@dataclass
class EvaluationData:
    """Observations and predictions at land cells for one split."""

    split: str
    obs: np.ndarray                    # (T, N) mm/day
    preds: dict[str, np.ndarray]       # name -> (T, N) mm/day
    years: np.ndarray
    months: np.ndarray
    dates: np.ndarray
    static: StaticFields
    prepared_dir: Path
    display_names: dict[str, str] = field(default_factory=dict)
    active: np.ndarray | None = None
    brk: np.ndarray | None = None

    @property
    def mask(self) -> np.ndarray:
        return self.static.mask

    @property
    def cell_lat(self) -> np.ndarray:
        return np.meshgrid(self.static.lat, self.static.lon, indexing="ij")[0][self.mask]

    @property
    def cell_lon(self) -> np.ndarray:
        return np.meshgrid(self.static.lat, self.static.lon, indexing="ij")[1][self.mask]

    def to_map(self, values: np.ndarray) -> np.ndarray:
        """Scatter ``(N,)`` land values back onto the ``(H, W)`` grid (NaN elsewhere)."""
        out = np.full(self.mask.shape, np.nan, dtype="float32")
        out[self.mask] = values
        return out

    def label(self, name: str) -> str:
        return self.display_names.get(name, name)


def _prediction_path(cfg: dict, name: str, split: str) -> Path:
    return Path(cfg["paths"]["output_dir"]) / "predictions" / f"{name}_{split}.npy"


def compute_predictions(cfg: dict, recompute: bool = False) -> dict[str, dict]:
    """Predict the evaluation split with every model and baseline; cache land-only arrays."""
    split = cfg.get("split", "test")
    prepared = Path(cfg["paths"]["prepared_dir"])
    static = load_static(prepared)
    data = load_split(prepared, split, mmap=True)
    scale = int(cfg["data"]["scale_factor"])
    divisor = float(cfg["data"]["tp_transform_divisor"])
    device = select_device(cfg["runtime"].get("device", "auto"))
    info: dict[str, dict] = {}

    for name, ckpt_file in cfg.get("models", {}).items():
        path = _prediction_path(cfg, name, split)
        ckpt_path = Path(cfg["paths"]["checkpoint_dir"]) / ckpt_file
        model, ckpt = model_from_checkpoint(ckpt_path, device=device, scale=scale)
        channels = list(ckpt["in_vars"])
        info[name] = {"type": "model", "checkpoint": ckpt_file, "epoch": int(ckpt["epoch"]),
                      "in_vars": [cfg["data"]["variables"][c] for c in channels],
                      "val_rmse": float(np.sqrt(ckpt["val_mse"]))}
        if path.exists() and not recompute:
            log.info("%s: using cached predictions %s", name, path)
            continue
        log.info("%s: predicting %d days on %s (epoch %d, %d inputs)", name, len(data), device,
                 ckpt["epoch"], len(channels))
        full = predict(model, data.X[:, channels], data.months, int(cfg.get("batch_size", 15)), device)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, full[:, static.mask])

    for name, method in cfg.get("baselines", {}).items():
        path = _prediction_path(cfg, name, split)
        info[name] = {"type": "baseline", "method": method}
        if path.exists() and not recompute:
            continue
        log.info("%s: %s interpolation of ERA5 tp", name, method)
        full = interpolate_coarse_precip(data.X[:, 0], scale, method, divisor)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, full[:, static.mask])
    return info


def load_evaluation_data(cfg: dict) -> EvaluationData:
    """Load observations, cached predictions and active/break days for the evaluation split."""
    split = cfg.get("split", "test")
    prepared = Path(cfg["paths"]["prepared_dir"])
    static = load_static(prepared)
    if static.lat is None:
        raise FileNotFoundError(f"{prepared}/grid.npz is missing; run scripts/preprocess.py")
    data = load_split(prepared, split, mmap=True)
    obs = np.asarray(data.y)[:, static.mask]
    names = list(cfg.get("models", {})) + list(cfg.get("baselines", {}))
    preds = {}
    for name in names:
        path = _prediction_path(cfg, name, split)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run scripts/evaluate.py first")
        preds[name] = np.load(path)
    ev = EvaluationData(split=split, obs=obs, preds=preds, years=data.years, months=data.months,
                        dates=data.dates, static=static, prepared_dir=prepared,
                        display_names=dict(cfg.get("display_names", {})))
    ab = cfg["active_break"]
    region = cfg["regions"][ab["region"]]
    cmz = box_mask(static.lat, static.lon, region["lat"], region["lon"])[static.mask]
    ev.active, ev.brk = active_break_days(obs[:, cmz].mean(1), ev.years, float(ab["sd_threshold"]),
                                          int(ab["min_spell_days"]))
    return ev


def reference_thresholds(cfg: dict, static: StaticFields) -> dict[float, np.ndarray]:
    """Per-cell IMD wet-day percentiles from the reference (training) seasons."""
    ref = load_split(cfg["paths"]["prepared_dir"], cfg["indices"]["threshold_reference_split"], mmap=True)
    y = np.asarray(ref.y)[:, static.mask]
    wet = float(cfg["indices"]["wet_day_threshold_mm"])
    return {float(q): ix.percentile_thresholds(y, q, wet) for q in cfg["indices"]["percentiles"]}


def run_evaluation(cfg: dict, recompute: bool = False) -> dict[str, pd.DataFrame]:
    """Compute predictions (if needed) and write all result tables."""
    info = compute_predictions(cfg, recompute=recompute)
    ev = load_evaluation_data(cfg)
    split = ev.split
    wet = float(cfg["indices"]["wet_day_threshold_mm"])
    heavy = float(cfg["indices"]["heavy_rain_threshold_mm"])
    out_dir = Path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("evaluating %d days, %d seasons, %d land cells; %d active and %d break days",
             len(ev.years), len(np.unique(ev.years)), ev.obs.shape[1], ev.active.sum(), ev.brk.sum())

    # 1. benchmark table (original definitions)
    bench = pd.DataFrame({n: bm.benchmark_row(p, ev.obs, ev.years, ev.active, ev.brk, wet, heavy)
                          for n, p in ev.preds.items()}).T
    bench.index.name = "product"
    bench.to_csv(out_dir / f"benchmark_{split}.csv", float_format="%.4f")
    ref = pd.DataFrame(bm.REFERENCE_RESULTS).T
    pd.concat([ref, bench[bm.BENCHMARK_COLUMNS]])[bm.BENCHMARK_COLUMNS].to_csv(
        out_dir / f"benchmark_{split}_with_reference.csv", float_format="%.2f")

    # 2. extended metrics with reference-period thresholds
    thresholds = reference_thresholds(cfg, ev.static)
    obs_idx = ix.compute_indices(ev.obs, ev.years, thresholds, wet, heavy)
    ext_rows, idx_maps = {}, {"IMD": obs_idx}
    for name, pred in ev.preds.items():
        ext_rows[name], idx_maps[name] = bm.extended_row(pred, ev.obs, ev.years, obs_idx, thresholds, wet, heavy)
    imd_row = {f"{k}_mean": float(np.nanmean(v)) for k, v in obs_idx.items()}
    extended = pd.DataFrame(ext_rows).T
    extended.index.name = "product"
    extended.to_csv(out_dir / f"extended_metrics_{split}.csv", float_format="%.4f")
    index_means = pd.DataFrame({n: {k: float(np.nanmean(v)) for k, v in m.items()} for n, m in idx_maps.items()}).T
    index_means.index.name = "product"
    index_means.to_csv(out_dir / f"index_means_{split}.csv", float_format="%.4f")

    # 3. regional errors
    regions = partition_regions(ANALYSIS_REGIONS, ev.static.lat, ev.static.lon, ev.mask, ev.static.elevation_m)
    reg_rows = []
    for rname, rmask in regions.items():
        sel = rmask[ev.mask]
        if not sel.any():          # possible on small or synthetic domains
            continue
        o = ev.obs[:, sel]
        for name, pred in ev.preds.items():
            p = pred[:, sel]
            r95 = ix.percentile_total(p, ev.years, thresholds[95.0][sel]) - obs_idx["R95pTOT"][sel]
            reg_rows.append({"region": rname, "product": name, "cells": int(sel.sum()),
                             "obs_mean_mm_day": float(o.mean()),
                             "RMSE": float(mt.rmse_map(p, o).mean()), "mean_bias": float(mt.bias_map(p, o).mean()),
                             "temporal_r": float(np.nanmean(mt.temporal_correlation_map(p, o))),
                             "R95pTOT_bias": float(np.nanmean(r95))})
    regional = pd.DataFrame(reg_rows)
    regional.to_csv(out_dir / f"regional_metrics_{split}.csv", index=False, float_format="%.4f")

    # 4. errors by observed intensity
    int_rows = []
    for name, pred in ev.preds.items():
        ce = mt.conditional_errors(pred, ev.obs, INTENSITY_BINS_MM)
        for i, lo in enumerate(ce["lower"]):
            int_rows.append({"product": name, "obs_class_lower_mm": lo, "count": int(ce["count"][i]),
                             "obs_mean": ce["obs_mean"][i], "pred_mean": ce["pred_mean"][i],
                             "bias": ce["bias"][i], "rmse": ce["rmse"][i]})
    intensity = pd.DataFrame(int_rows)
    intensity.to_csv(out_dir / f"intensity_metrics_{split}.csv", index=False, float_format="%.4f")

    obs_tot = np.array([ev.obs[ev.years == y].mean(1).sum() for y in np.unique(ev.years)])
    meta = {
        "split": split,
        "seasons": sorted(int(y) for y in np.unique(ev.years)),
        "days": int(len(ev.years)),
        "land_cells": int(ev.mask.sum()),
        "active_days": int(ev.active.sum()),
        "break_days": int(ev.brk.sum()),
        "imd_aimr_mean_mm": float(obs_tot.mean()),
        "imd_aimr_cov_percent": float(100 * obs_tot.std() / obs_tot.mean()),
        "imd_aimr_reported_by_chandel2025": bm.REFERENCE_IMD_AIMR,
        "products": info,
        "imd_index_means": imd_row,
        "region_cells": {k: int(v.sum()) for k, v in regions.items()},
        "threshold_reference": {
            "split": cfg["indices"]["threshold_reference_split"],
            "wet_day_mm": wet,
            "percentiles": cfg["indices"]["percentiles"],
            "land_mean_threshold_mm": {f"P{q:g}": float(np.nanmean(t)) for q, t in thresholds.items()},
        },
    }
    save_json(meta, out_dir / f"evaluation_metadata_{split}.json")
    log.info("results written to %s", out_dir)
    return {"benchmark": bench, "extended": extended, "regional": regional, "intensity": intensity,
            "index_means": index_means}


def compare_with_reference(table: pd.DataFrame, reference_csv: str | Path, atol: float,
                           rtol: float = 0.0) -> pd.DataFrame:
    """Absolute differences between a new benchmark table and a stored one (common cells only).

    ``diff.attrs["within_tolerance"]`` is True when every difference satisfies
    ``|new - ref| <= atol + rtol * |ref|``.
    """
    ref = pd.read_csv(reference_csv, index_col=0)
    rows = [r for r in table.index if r in ref.index]
    cols = [c for c in bm.BENCHMARK_COLUMNS if c in ref.columns and c in table.columns]
    new_vals = table.loc[rows, cols].astype(float)
    ref_vals = ref.loc[rows, cols].astype(float)
    diff = (new_vals - ref_vals).abs()
    allowed = atol + rtol * ref_vals.abs()
    diff.attrs["max_abs_diff"] = float(np.nanmax(diff.values))
    diff.attrs["within_tolerance"] = bool(((diff <= allowed) | diff.isna()).all().all())
    return diff


__all__ = ["ANALYSIS_REGIONS", "EvaluationData", "compare_with_reference", "compute_predictions",
           "load_evaluation_data", "reference_thresholds", "run_evaluation"]
