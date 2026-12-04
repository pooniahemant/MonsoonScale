"""Shared fixtures: a small synthetic archive and the matching configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from monsoonscale.config import load_config
from monsoonscale.data.preprocess import prepare_dataset
from monsoonscale.data.synthetic import make_synthetic_archive

REPO = Path(__file__).resolve().parents[1]


def synthetic_config(tmp: Path) -> dict:
    overrides = {"paths": {k: str(tmp / v) for k, v in {
        "data_root": "data", "prepared_dir": "prepared", "checkpoint_dir": "checkpoints",
        "output_dir": "outputs", "results_dir": "results", "figures_dir": "figures"}.items()}}
    return load_config(REPO / "configs" / "synthetic.yaml", overrides)


@pytest.fixture(scope="session")
def synthetic_cfg(tmp_path_factory) -> dict:
    """Configuration pointing at a freshly generated and preprocessed synthetic archive."""
    tmp = tmp_path_factory.mktemp("synthetic")
    cfg = synthetic_config(tmp)
    years = sorted({y for ys in cfg["splits"].values() for y in ys})
    s = cfg["synthetic"]
    make_synthetic_archive(cfg["paths"]["data_root"], years, n_lat=s["n_lat"], n_lon=s["n_lon"], seed=s["seed"])
    prepare_dataset(cfg)
    return cfg
