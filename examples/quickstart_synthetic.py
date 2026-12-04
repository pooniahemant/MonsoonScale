"""End-to-end MonsoonScale workflow on synthetic data, using the package API.

    python examples/quickstart_synthetic.py

Runs on a CPU in under a minute and writes to outputs/examples/synthetic/.
The synthetic fields are random numbers with the layout of the real archive:
this example shows how the pieces fit together; its numbers mean nothing.
"""

from pathlib import Path

import numpy as np

from monsoonscale.config import load_config
from monsoonscale.data.dataset import load_split, load_static
from monsoonscale.data.preprocess import prepare_dataset
from monsoonscale.data.synthetic import make_synthetic_archive
from monsoonscale.evaluation import metrics
from monsoonscale.evaluation.indices import compute_indices, percentile_thresholds
from monsoonscale.evaluation.inference import interpolate_coarse_precip, predict
from monsoonscale.models.ynet import count_parameters, model_from_checkpoint
from monsoonscale.training import train
from monsoonscale.utils.logging import setup_logging

REPO = Path(__file__).resolve().parents[1]
WORK = REPO / "outputs" / "examples" / "synthetic"


def main() -> None:
    setup_logging("WARNING")

    # 1. Configuration: configs/synthetic.yaml, redirected to a scratch folder.
    paths = {"data_root": "data", "prepared_dir": "prepared", "checkpoint_dir": "checkpoints",
             "output_dir": ".", "results_dir": "results", "figures_dir": "figures"}
    cfg = load_config(REPO / "configs" / "synthetic.yaml",
                      {"paths": {k: str(WORK / v) for k, v in paths.items()}})
    years = sorted({y for ys in cfg["splits"].values() for y in ys})

    # 2. Raw files -> prepared arrays. Statistics are fitted on cfg["splits"]["train"] only.
    s = cfg["synthetic"]
    make_synthetic_archive(cfg["paths"]["data_root"], years, n_lat=s["n_lat"], n_lon=s["n_lon"], seed=s["seed"])
    prepare_dataset(cfg)
    static = load_static(cfg["paths"]["prepared_dir"])
    print(f"normalisation fitted on seasons {static.stats.fitted_on}; "
          f"{int(static.mask.sum())} valid target cells")

    # 3. Train a tiny Y-Net (2 epochs) and reload the best checkpoint.
    result = train(cfg)
    model, ckpt = model_from_checkpoint(result.checkpoint)
    print(f"trained {count_parameters(model):,} parameters; best epoch {result.best_epoch}, "
          f"validation RMSE {result.best_val_rmse:.2f}")

    # 4. Predict the test seasons and compare with an interpolation baseline.
    test = load_split(cfg["paths"]["prepared_dir"], "test", channels=list(ckpt["in_vars"]))
    m = static.mask
    obs = test.y[:, m]
    products = {
        "Y-Net": predict(model, test.X, test.months)[:, m],
        "bilinear": interpolate_coarse_precip(test.X[:, 0], method="bilinear")[:, m],
    }

    # 5. Metrics and indices, with extreme thresholds from the training seasons.
    train_y = load_split(cfg["paths"]["prepared_dir"], "train").y[:, m]
    thresholds = {95: percentile_thresholds(train_y, 95)}
    obs_idx = compute_indices(obs, test.years, thresholds)
    print(f"\n{'product':<10} {'RMSE':>6} {'r':>6} {'wet-day freq':>13} {'Rx1day':>7}")
    print(f"{'observed':<10} {'':>6} {'':>6} {np.nanmean(obs_idx['wet_day_frequency']):13.2f} "
          f"{np.nanmean(obs_idx['Rx1day']):7.1f}")
    for name, pred in products.items():
        idx = compute_indices(pred, test.years, thresholds)
        print(f"{name:<10} {metrics.rmse_map(pred, obs).mean():6.2f} "
              f"{np.nanmean(metrics.temporal_correlation_map(pred, obs)):6.2f} "
              f"{np.nanmean(idx['wet_day_frequency']):13.2f} {np.nanmean(idx['Rx1day']):7.1f}")
    print("\nSynthetic data: these numbers only show that the pipeline runs.")


if __name__ == "__main__":
    main()
