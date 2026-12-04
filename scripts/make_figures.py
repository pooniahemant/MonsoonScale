#!/usr/bin/env python
"""Render Figures 1-8 and the overview figure from cached evaluation predictions.

    python scripts/make_figures.py --config configs/evaluation.yaml
    python scripts/make_figures.py --config configs/evaluation.yaml --only fig03_samples fig05_extremes

Run scripts/evaluate.py first. Compact PNGs are written to figures/ and the
full-resolution versions (PDF and 300-dpi PNG) to figures/full_resolution/.
"""

from monsoonscale.cli import base_parser, config_from_args
from monsoonscale.evaluation.pipeline import load_evaluation_data
from monsoonscale.visualization.figures import make_all_figures


def main() -> None:
    parser = base_parser("Render publication figures.", "configs/evaluation.yaml")
    parser.add_argument("--only", nargs="+", default=None, help="figure names to render")
    args = parser.parse_args()
    cfg = config_from_args(args)
    saved = make_all_figures(load_evaluation_data(cfg), cfg, only=args.only)
    for name, paths in saved.items():
        print(name, "->", ", ".join(str(p) for p in paths.values()))


if __name__ == "__main__":
    main()
