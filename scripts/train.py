#!/usr/bin/env python
"""Train Y-Net on prepared arrays.

    python scripts/train.py --config configs/training.yaml
    python scripts/train.py --config configs/training.yaml --run-name ynet_tp --in-vars tp
    python scripts/train.py --config configs/training.yaml --resume --epochs 50

On a shared GPU machine, submit this command through the local job scheduler
rather than starting it directly. About 18 s per epoch on one NVIDIA GB10.
"""

from monsoonscale.cli import base_parser, config_from_args
from monsoonscale.training import train


def main() -> None:
    parser = base_parser("Train Y-Net on prepared arrays.", "configs/training.yaml")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--in-vars", nargs="+", default=None, help="predictor names, tp first")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="continue from <run>_last.pt")
    args = parser.parse_args()

    extra: dict = {}
    training: dict = {}
    if args.epochs is not None:
        training["epochs"] = args.epochs
    if args.resume:
        training["resume"] = True
    if training:
        extra["training"] = training
    if args.run_name:
        extra["run_name"] = args.run_name
    if args.in_vars:
        extra["in_vars"] = args.in_vars
    cfg = config_from_args(args, extra)
    result = train(cfg)
    print(f"best epoch {result.best_epoch}: validation RMSE {result.best_val_rmse:.2f} mm/day -> {result.checkpoint}")


if __name__ == "__main__":
    main()
