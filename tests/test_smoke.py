"""End-to-end smoke test on synthetic data: train -> evaluate -> predict (CPU, < 1 minute)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from monsoonscale.evaluation.benchmark import BENCHMARK_COLUMNS
from monsoonscale.evaluation.pipeline import compare_with_reference, run_evaluation
from monsoonscale.training import train

REPO = Path(__file__).resolve().parents[1]


def test_train_evaluate_predict(synthetic_cfg, tmp_path):
    result = train(synthetic_cfg)
    ckpt_dir = Path(synthetic_cfg["paths"]["checkpoint_dir"])
    assert (ckpt_dir / "synthetic_ynet_best.pt").exists() and (ckpt_dir / "synthetic_ynet_last.pt").exists()
    assert len(result.history) == synthetic_cfg["training"]["epochs"]
    assert np.isfinite(result.best_val_rmse)

    tables = run_evaluation(synthetic_cfg)
    bench = tables["benchmark"]
    assert set(bench.index) == {"synthetic_ynet", "ERA5_1deg_bilinear"}
    assert bench[BENCHMARK_COLUMNS].notna().all().all()
    results = Path(synthetic_cfg["paths"]["results_dir"])
    for name in ("benchmark_test.csv", "extended_metrics_test.csv", "regional_metrics_test.csv",
                 "intensity_metrics_test.csv", "evaluation_metadata_test.json"):
        assert (results / name).exists(), name

    # a table compared with itself is within any tolerance
    diff = compare_with_reference(bench, results / "benchmark_test.csv", atol=1e-3)
    assert diff.attrs["within_tolerance"]

    # cached predictions are reused and give identical tables
    again = run_evaluation(synthetic_cfg)["benchmark"]
    pd.testing.assert_frame_equal(bench, again)

    # command-line prediction to NetCDF
    out = tmp_path / "pred.nc"
    p = synthetic_cfg["paths"]
    cmd = [sys.executable, str(REPO / "scripts" / "predict.py"), "--config", str(REPO / "configs" / "synthetic.yaml"),
           "--data-root", str(p["data_root"]), "--prepared-dir", str(p["prepared_dir"]),
           "--checkpoint-dir", str(p["checkpoint_dir"]), "--device", "cpu",
           "--checkpoint", "synthetic_ynet_best.pt", "--years", "2005", "--out", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    with xr.open_dataset(out) as ds:
        assert ds["pr"].shape == (122, 32, 36)
        assert float(ds["pr"].min()) >= 0.0


def test_resume_continues_from_last_checkpoint(synthetic_cfg):
    cfg = {**synthetic_cfg, "run_name": "resume_check",
           "training": {**synthetic_cfg["training"], "epochs": 1}}
    train(cfg)
    cfg["training"] = {**cfg["training"], "epochs": 2, "resume": True}
    result = train(cfg)
    assert [h["epoch"] for h in result.history] == [1, 2]
