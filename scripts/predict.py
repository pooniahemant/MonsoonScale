#!/usr/bin/env python
"""Downscale ERA5 predictors for chosen monsoon seasons and write NetCDF.

    python scripts/predict.py --checkpoint ynet_lean9_best.pt --years 2000 2017 --out outputs/ynet_2000_2017.nc

Raw ERA5 files are read for the requested seasons and scaled with the
normalisation statistics stored in the prepared directory (fitted on the
training seasons). Output: variable ``pr`` (mm/day) on the 0.25-degree IMD
grid, with cells outside the IMD land mask set to NaN.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from monsoonscale.cli import base_parser, config_from_args
from monsoonscale.data.dataset import load_static
from monsoonscale.data.preprocess import apply_normalization, build_split, month_index
from monsoonscale.data.sources import SourceLayout
from monsoonscale.evaluation.inference import predict
from monsoonscale.models.ynet import model_from_checkpoint
from monsoonscale.utils.device import select_device


def main() -> None:
    parser = base_parser("Downscale ERA5 predictors to 0.25 degree.", "configs/default.yaml")
    parser.add_argument("--checkpoint", required=True, help="file name in checkpoint_dir, or a path")
    parser.add_argument("--years", nargs="+", type=int, required=True)
    parser.add_argument("--out", required=True, help="output NetCDF file")
    args = parser.parse_args()
    cfg = config_from_args(args)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        ckpt_path = Path(cfg["paths"]["checkpoint_dir"]) / args.checkpoint
    device = select_device(cfg["runtime"].get("device", "auto"))
    model, ckpt = model_from_checkpoint(ckpt_path, device=device, scale=int(cfg["data"]["scale_factor"]))
    static = load_static(cfg["paths"]["prepared_dir"])
    variables = cfg["data"]["variables"]

    layout = SourceLayout.from_config(cfg)
    X_raw, _, dates = build_split(layout, variables, args.years)
    X = apply_normalization(X_raw, static.stats)[:, list(ckpt["in_vars"])]
    pred = predict(model, X, month_index(dates), batch_size=15, device=device)
    pred = np.where(static.mask, pred, np.nan).astype("float32")

    ds = xr.Dataset(
        {"pr": (("time", "lat", "lon"), pred,
                {"units": "mm day-1", "long_name": "downscaled daily precipitation (Y-Net)"})},
        coords={"time": pd.DatetimeIndex(dates), "lat": static.lat, "lon": static.lon},
        attrs={"source": f"MonsoonScale, checkpoint {ckpt_path.name} (epoch {ckpt['epoch']})",
               "predictors": ", ".join(variables[c] for c in ckpt["in_vars"]),
               "note": "IMD day D is predicted from ERA5 day D-1 (00-23 UTC)"},
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(args.out)
    print(f"wrote {args.out}: {pred.shape[0]} days")


if __name__ == "__main__":
    main()
