"""Configuration, preprocessing and leakage checks on the synthetic archive."""

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from monsoonscale.config import load_config
from monsoonscale.data.dataset import load_split, load_static, resolve_channels
from monsoonscale.data.preprocess import (
    _check_splits,
    apply_normalization,
    fit_normalization,
    inverse_tp_transform,
    tp_transform,
)
from monsoonscale.data.sources import SourceLayout, load_era5_season, load_imd_season

REPO = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- config
def test_config_inheritance_env_and_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("MONSOONSCALE_DATA_ROOT", str(tmp_path / "root"))
    cfg = load_config(REPO / "configs" / "evaluation.yaml")
    assert cfg["data"]["variables"][0] == "tp"                  # inherited from default.yaml
    assert cfg["paths"]["imd_dir"] == tmp_path / "root" / "imd" / "rain_jjas_0p25"
    assert cfg["paths"]["results_dir"] == REPO / "results"      # relative to the repository
    over = load_config(REPO / "configs" / "training.yaml", {"paths": {"data_root": str(tmp_path / "x")}})
    assert over["paths"]["prepared_dir"] == tmp_path / "x" / "prepared"


def test_repository_splits_are_disjoint_and_complete():
    cfg = load_config(REPO / "configs" / "default.yaml")
    s = {k: set(v) for k, v in cfg["splits"].items()}
    assert len(s["train"]) == len(s["test"]) == 40 and len(s["val"]) == 6
    assert not (s["train"] & s["test"]) and not (s["train"] & s["val"]) and not (s["test"] & s["val"])
    assert s["train"] | s["test"] | s["val"] == set(range(1940, 2026))


def test_overlapping_splits_are_rejected():
    with pytest.raises(ValueError):
        _check_splits({"train": [2000, 2001], "test": [2001]})


# ----------------------------------------------------------------------------- transforms
def test_tp_transform_roundtrip_and_clipping():
    x = np.array([-0.01, 0.0, 1.0, 250.0])
    y = tp_transform(x)
    assert y[0] == 0.0
    np.testing.assert_allclose(inverse_tp_transform(y), np.clip(x, 0, None), rtol=1e-12)


def test_normalization_uses_training_data_only():
    rng = np.random.default_rng(0)
    variables = ["tp", "t2m"]
    X_train = rng.normal(10, 2, size=(50, 2, 4, 5)).astype("float32")
    X_test = rng.normal(30, 9, size=(20, 2, 4, 5)).astype("float32")
    stats = fit_normalization(X_train, variables)
    assert stats.mean["t2m"] == pytest.approx(float(X_train[:, 1].mean()))
    Z_train = apply_normalization(X_train, stats)
    assert abs(Z_train[:, 1].mean()) < 1e-5 and Z_train[:, 1].std() == pytest.approx(1.0, rel=1e-5)
    # scaling the test set never changes the fitted statistics
    apply_normalization(X_test, stats)
    assert stats.mean["t2m"] == pytest.approx(float(X_train[:, 1].mean()))
    with pytest.raises(ValueError):
        fit_normalization(X_train, ["t2m", "tp"])


def test_resolve_channels():
    v = ["tp", "t2m", "msl"]
    assert resolve_channels(["tp", "msl"], v) == [0, 2]
    with pytest.raises(ValueError):
        resolve_channels(["t2m"], v)


# ----------------------------------------------------------------------------- synthetic pipeline
def test_era5_lag_alignment(synthetic_cfg):
    layout = SourceLayout.from_config(synthetic_cfg)
    year = synthetic_cfg["splits"]["train"][0]
    tp = load_era5_season(layout, "tp", year)
    with xr.open_dataset(layout.era5_path("tp", year)) as ds:
        raw = ds["tp"].sortby("lat").values
    np.testing.assert_array_equal(tp, raw[0:122])          # 31 May .. 29 Sep
    rain, dates = load_imd_season(layout, year)
    assert str(dates[0])[:10] == f"{year}-06-01" and rain.shape[0] == 122


def test_prepared_arrays(synthetic_cfg):
    prepared = synthetic_cfg["paths"]["prepared_dir"]
    static = load_static(prepared)
    n_train = 122 * len(synthetic_cfg["splits"]["train"])
    train = load_split(prepared, "train")
    test = load_split(prepared, "test")
    assert train.X.shape == (n_train, 9, 8, 9) and train.y.shape == (n_train, 32, 36)
    assert not np.isnan(train.X).any() and not np.isnan(test.y).any()
    assert set(np.unique(train.months)) == {0, 1, 2, 3}
    assert static.mask.any() and not static.mask.all()
    assert static.lat.shape == (32,) and static.lat_coarse.shape == (8,)
    # climatology comes from training seasons only
    expected = np.stack([train.y[train.months == m].mean(0) for m in range(4)])
    np.testing.assert_allclose(static.clim_mm, expected, rtol=1e-6)
    meta = json.loads((Path(prepared) / "norm_stats.json").read_text())
    assert meta["fitted_on_years"] == synthetic_cfg["splits"]["train"]
    # z-scored predictors have zero mean on the training split only
    assert abs(train.X[:, 1].mean()) < 1e-4


def test_replace_marker_overrides_inherited_mapping():
    cfg = load_config(REPO / "configs" / "synthetic.yaml")
    assert list(cfg["models"]) == ["synthetic_ynet"]
    assert list(cfg["baselines"]) == ["ERA5_1deg_bilinear"]
    assert "ynet_lean9" in cfg["display_names"]          # ordinary mappings are still merged
