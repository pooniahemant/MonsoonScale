"""Build model-ready arrays from the raw seasonal files.

Steps (``prepare_dataset``):

1. derive the IMD domain mask from the training seasons;
2. stack the ERA5 predictors (``(T, C, 34, 36)``) and IMD targets (``(T, 136, 144)``)
   for the train, validation and test seasons;
3. fit per-variable mean and standard deviation on the **training seasons only**;
4. scale the predictors: ``log1p(tp) / 5`` for precipitation (a fixed transform)
   and z-scores for all other variables;
5. compute the monthly rainfall climatology (June-September) from the
   **training seasons only**, and the scaled elevation ``log1p(elev) / 10``;
6. write everything to ``prepared_dir`` together with ``norm_stats.json`` and
   ``grid.npz``.

Nothing derived from the validation or test seasons enters any fitted quantity.
The arrays written here are bit-for-bit identical to those of the original
``02_preprocess.ipynb`` notebook (verified in ``docs/reproducibility.md``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from monsoonscale.data.sources import (
    SourceLayout,
    load_elevation,
    load_era5_season,
    load_grid,
    load_imd_season,
)
from monsoonscale.utils.logging import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- transforms
def tp_transform(tp_mm: np.ndarray, divisor: float = 5.0) -> np.ndarray:
    """Scale precipitation: ``log1p(max(tp, 0)) / divisor``."""
    return np.log1p(np.clip(tp_mm, 0, None)) / divisor


def inverse_tp_transform(tp_scaled: np.ndarray, divisor: float = 5.0) -> np.ndarray:
    """Invert :func:`tp_transform` (returns mm/day)."""
    return np.expm1(tp_scaled * divisor)


@dataclass
class NormalizationStats:
    """Fitted scaling parameters. Precipitation uses a fixed transform; the
    other variables use z-scores with training-season mean and std."""

    variables: list[str]
    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)
    tp_divisor: float = 5.0
    fitted_on: list[int] = field(default_factory=list)

    def to_json(self, path: str | Path) -> None:
        """Write the stats in the layout of the original ``norm_stats.json``."""
        payload = {
            "vars": self.variables,
            "tp_transform": f"log1p(x)/{self.tp_divisor:g}",
            "stats": {v: {"mean": self.mean[v], "std": self.std[v]} for v in self.variables[1:]},
            "fitted_on_years": self.fitted_on,
        }
        Path(path).write_text(json.dumps(payload, indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> NormalizationStats:
        payload = json.loads(Path(path).read_text())
        divisor = float(payload.get("tp_transform", "log1p(x)/5").split("/")[-1])
        stats = payload["stats"]
        return cls(variables=payload["vars"],
                   mean={v: s["mean"] for v, s in stats.items()},
                   std={v: s["std"] for v, s in stats.items()},
                   tp_divisor=divisor, fitted_on=payload.get("fitted_on_years", []))


def fit_normalization(X_train: np.ndarray, variables: list[str], tp_divisor: float = 5.0,
                      years: list[int] | None = None) -> NormalizationStats:
    """Fit z-score parameters on raw training predictors ``(T, C, H, W)``.

    Statistics are pooled over all training days and grid cells, per variable.
    Channel 0 (precipitation) is not z-scored.
    """
    if variables[0] != "tp":
        raise ValueError("channel 0 must be precipitation ('tp')")
    stats = NormalizationStats(variables=list(variables), tp_divisor=tp_divisor, fitted_on=list(years or []))
    for i, v in enumerate(variables[1:], start=1):
        stats.mean[v] = float(X_train[:, i].mean())
        stats.std[v] = float(X_train[:, i].std())
    return stats


def apply_normalization(X: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    """Return a scaled copy of raw predictors ``(T, C, H, W)``."""
    X = X.copy()
    X[:, 0] = tp_transform(X[:, 0], stats.tp_divisor)
    for i, v in enumerate(stats.variables[1:], start=1):
        X[:, i] = (X[:, i] - stats.mean[v]) / stats.std[v]
    return X


# --------------------------------------------------------------------------- building blocks
def derive_land_mask(layout: SourceLayout, years: list[int]) -> np.ndarray:
    """IMD domain mask: True where IMD reports rain > 0 on at least one day of ``years``.

    IMD stores ocean and padding cells as 0, so cells that are never wet are
    outside the observational domain.
    """
    always_dry = None
    for year in years:
        rain, _ = load_imd_season(layout, year)
        dry = (rain <= 0).all(axis=0)
        always_dry = dry if always_dry is None else (always_dry & dry)
    return ~always_dry


def build_split(layout: SourceLayout, variables: list[str], years: list[int]
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack raw predictors, targets and dates for a list of seasons.

    Returns
    -------
    X : ``(T, C, H_c, W_c)`` float32, physical units
    y : ``(T, H_f, W_f)`` float32, mm/day
    dates : ``(T,)`` datetime64 (IMD dates)
    """
    Xs, ys, ds = [], [], []
    for year in years:
        Xs.append(np.stack([load_era5_season(layout, v, year) for v in variables], axis=1))
        y, t = load_imd_season(layout, year)
        ys.append(y)
        ds.append(t)
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ds)


def month_index(dates: np.ndarray, first_month: int = 6) -> np.ndarray:
    """0 = June ... 3 = September."""
    return (pd.DatetimeIndex(dates).month.values - first_month).astype("int64")


def monthly_climatology(y: np.ndarray, months: np.ndarray, n_months: int = 4) -> np.ndarray:
    """Mean rainfall per calendar month, ``(n_months, H, W)`` in mm/day."""
    return np.stack([y[months == m].mean(0) for m in range(n_months)])


# --------------------------------------------------------------------------- pipeline
def prepare_dataset(cfg: dict, out_dir: str | Path | None = None) -> Path:
    """Run the full preprocessing pipeline described in the module docstring."""
    layout = SourceLayout.from_config(cfg)
    variables: list[str] = cfg["data"]["variables"]
    splits: dict[str, list[int]] = cfg["splits"]
    out = Path(out_dir or cfg["paths"]["prepared_dir"])
    out.mkdir(parents=True, exist_ok=True)

    _check_splits(splits)
    all_years = sorted({y for ys in splits.values() for y in ys})
    missing = layout.missing_files(variables, all_years)
    if missing:
        raise FileNotFoundError(f"{len(missing)} input files are missing, e.g. {missing[:3]}")

    mask_years = splits[cfg["mask"]["derive_from_split"]]
    log.info("deriving IMD domain mask from %d seasons", len(mask_years))
    mask = derive_land_mask(layout, mask_years)
    log.info("valid land cells: %d", int(mask.sum()))

    raw = {}
    for name in ("train", "val", "test"):
        log.info("loading %s seasons (%d)", name, len(splits[name]))
        raw[name] = build_split(layout, variables, splits[name])
        X, y, _ = raw[name]
        if np.isnan(X).any() or np.isnan(y).any():
            raise ValueError(f"NaN values in the {name} split")

    divisor = float(cfg["data"]["tp_transform_divisor"])
    stats = fit_normalization(raw["train"][0], variables, divisor, years=splits["train"])

    months_train = month_index(raw["train"][2])
    clim_mm = monthly_climatology(raw["train"][1], months_train, n_months=len(cfg["data"]["months"]))
    clim_norm = tp_transform(clim_mm, divisor).astype("float32")
    elev_m = load_elevation(layout)
    elev_norm = (np.log1p(elev_m) / float(cfg["data"]["elevation_transform_divisor"])).astype("float32")

    for name, (X, y, dates) in raw.items():
        np.save(out / f"X_{name}.npy", apply_normalization(X, stats).astype("float32"))
        np.save(out / f"y_{name}.npy", y.astype("float32"))
        np.save(out / f"month_{name}.npy", month_index(dates))
        np.save(out / f"dates_{name}.npy", dates)
    np.save(out / "clim_norm.npy", clim_norm)
    np.save(out / "clim_mm.npy", clim_mm)
    np.save(out / "elev_norm.npy", elev_norm)
    np.save(out / "mask.npy", mask)
    stats.to_json(out / "norm_stats.json")
    np.savez(out / "grid.npz", elevation_m=elev_m, **load_grid(layout, splits["train"][0]))
    (out / "splits.json").write_text(json.dumps(splits, indent=1))
    log.info("prepared arrays written to %s", out)
    return out


def _check_splits(splits: dict[str, list[int]]) -> None:
    sets = {k: set(v) for k, v in splits.items()}
    for a in sets:
        for b in sets:
            if a < b and sets[a] & sets[b]:
                raise ValueError(f"splits '{a}' and '{b}' share seasons: {sorted(sets[a] & sets[b])}")


__all__ = [
    "NormalizationStats",
    "apply_normalization",
    "build_split",
    "derive_land_mask",
    "fit_normalization",
    "inverse_tp_transform",
    "month_index",
    "monthly_climatology",
    "prepare_dataset",
    "tp_transform",
]
