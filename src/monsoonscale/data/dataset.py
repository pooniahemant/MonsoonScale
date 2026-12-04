"""Load prepared arrays and wrap them as PyTorch datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from monsoonscale.data.preprocess import NormalizationStats


@dataclass
class PreparedSplit:
    """One split of prepared data.

    Attributes
    ----------
    X : ``(T, C, H_c, W_c)`` scaled predictors (channel 0 = scaled tp)
    y : ``(T, H_f, W_f)`` IMD rainfall, mm/day
    months : ``(T,)`` 0 = June ... 3 = September
    dates : ``(T,)`` IMD dates
    """

    name: str
    X: np.ndarray
    y: np.ndarray
    months: np.ndarray
    dates: np.ndarray

    @property
    def years(self) -> np.ndarray:
        return pd.DatetimeIndex(self.dates).year.values

    def __len__(self) -> int:
        return len(self.months)

    def to_tensor_dataset(self) -> TensorDataset:
        return TensorDataset(torch.from_numpy(np.ascontiguousarray(self.X)),
                             torch.from_numpy(np.ascontiguousarray(self.y)),
                             torch.from_numpy(self.months))


@dataclass
class StaticFields:
    """Time-invariant fields on the target grid."""

    elev_norm: np.ndarray           # (H_f, W_f) log1p(elevation_m) / 10
    clim_norm: np.ndarray           # (4, H_f, W_f) log1p(monthly clim) / 5, training seasons
    clim_mm: np.ndarray             # (4, H_f, W_f) mm/day
    mask: np.ndarray                # (H_f, W_f) bool, IMD land cells
    stats: NormalizationStats
    lat: np.ndarray | None = None   # fine grid, ascending
    lon: np.ndarray | None = None
    lat_coarse: np.ndarray | None = None
    lon_coarse: np.ndarray | None = None
    elevation_m: np.ndarray | None = None


def resolve_channels(in_vars: list[str] | list[int], variables: list[str]) -> list[int]:
    """Translate variable names (or indices) to channel indices in ``variables``."""
    idx = [variables.index(v) if isinstance(v, str) else int(v) for v in in_vars]
    if idx[0] != 0:
        raise ValueError("the first input channel must be precipitation (index 0)")
    return idx


def load_split(prepared_dir: str | Path, split: str, channels: list[int] | None = None,
               mmap: bool = False) -> PreparedSplit:
    """Load one split. ``channels`` selects predictor channels (default: all)."""
    d = Path(prepared_dir)
    X = np.load(d / f"X_{split}.npy", mmap_mode="r" if mmap else None)
    if channels is not None:
        X = X[:, channels]
    return PreparedSplit(name=split, X=X,
                         y=np.load(d / f"y_{split}.npy", mmap_mode="r" if mmap else None),
                         months=np.load(d / f"month_{split}.npy"),
                         dates=np.load(d / f"dates_{split}.npy"))


def load_static(prepared_dir: str | Path) -> StaticFields:
    """Load the static fields and (if present) the grid coordinates."""
    d = Path(prepared_dir)
    grid = dict(np.load(d / "grid.npz")) if (d / "grid.npz").exists() else {}
    return StaticFields(
        elev_norm=np.load(d / "elev_norm.npy"),
        clim_norm=np.load(d / "clim_norm.npy"),
        clim_mm=np.load(d / "clim_mm.npy"),
        mask=np.load(d / "mask.npy").astype(bool),
        stats=NormalizationStats.from_json(d / "norm_stats.json"),
        lat=grid.get("lat_fine"), lon=grid.get("lon_fine"),
        lat_coarse=grid.get("lat_coarse"), lon_coarse=grid.get("lon_coarse"),
        elevation_m=grid.get("elevation_m"),
    )
