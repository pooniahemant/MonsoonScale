"""Downscale one monsoon season with a trained checkpoint and summarise it.

    export MONSOONSCALE_DATA_ROOT=/path/to/downscaling_project_data
    python examples/downscale_season.py --year 2017 --checkpoint ynet_lean9_best.pt

Needs the real data archive (data/README.md), its prepared/ directory
(scripts/preprocess.py) and a trained checkpoint. Raw ERA5 files for the
season are read and scaled with the normalisation statistics that were
fitted on the training seasons; the result is compared with IMD.
"""

import argparse
from pathlib import Path

import numpy as np

from monsoonscale.config import load_config
from monsoonscale.data.dataset import load_static
from monsoonscale.data.preprocess import apply_normalization, build_split, month_index
from monsoonscale.data.sources import SourceLayout
from monsoonscale.evaluation import metrics
from monsoonscale.evaluation.inference import interpolate_coarse_precip, predict
from monsoonscale.models.ynet import model_from_checkpoint

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, default=2017)
    parser.add_argument("--checkpoint", default="ynet_lean9_best.pt")
    parser.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    parser.add_argument("--prepared-dir", default=None, help="override paths.prepared_dir")
    args = parser.parse_args()

    overrides = {"paths": {"prepared_dir": args.prepared_dir}} if args.prepared_dir else None
    cfg = load_config(args.config, overrides)
    static = load_static(cfg["paths"]["prepared_dir"])
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        ckpt_path = Path(cfg["paths"]["checkpoint_dir"]) / args.checkpoint
    model, ckpt = model_from_checkpoint(ckpt_path)

    variables = cfg["data"]["variables"]
    X_raw, y, dates = build_split(SourceLayout.from_config(cfg), variables, [args.year])
    X = apply_normalization(X_raw, static.stats)[:, list(ckpt["in_vars"])]
    pred = predict(model, X, month_index(dates))
    bil = interpolate_coarse_precip(X[:, 0], method="bilinear")

    m = static.mask
    test_years = set(cfg["splits"]["test"])
    role = "test" if args.year in test_years else ("training" if args.year in cfg["splits"]["train"] else "validation")
    print(f"JJAS {args.year} ({role} season), {len(dates)} days, checkpoint {ckpt_path.name} (epoch {ckpt['epoch']})")
    print(f"{'':<10} {'land-mean total (mm)':>21} {'RMSE':>6} {'daily r':>8}")
    print(f"{'IMD':<10} {y[:, m].mean(1).sum():21.0f}")
    for name, field in {"Y-Net": pred, "bilinear": bil}.items():
        print(f"{name:<10} {field[:, m].mean(1).sum():21.0f} {metrics.rmse_map(field[:, m], y[:, m]).mean():6.2f} "
              f"{np.nanmean(metrics.temporal_correlation_map(field[:, m], y[:, m])):8.2f}")


if __name__ == "__main__":
    main()
