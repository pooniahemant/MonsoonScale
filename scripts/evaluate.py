#!/usr/bin/env python
"""Evaluate trained models and interpolation baselines on the held-out test seasons.

    python scripts/evaluate.py --config configs/evaluation.yaml
    python scripts/evaluate.py --config configs/evaluation.yaml --recompute --device cpu
"""

import pandas as pd

from monsoonscale.cli import base_parser, config_from_args
from monsoonscale.evaluation.benchmark import BENCHMARK_COLUMNS
from monsoonscale.evaluation.pipeline import run_evaluation


def main() -> None:
    parser = base_parser("Evaluate models on the held-out split.", "configs/evaluation.yaml")
    parser.add_argument("--recompute", action="store_true", help="ignore cached predictions")
    args = parser.parse_args()
    cfg = config_from_args(args)
    tables = run_evaluation(cfg, recompute=args.recompute)
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 160):
        print(tables["benchmark"][BENCHMARK_COLUMNS])


if __name__ == "__main__":
    main()
