#!/usr/bin/env python
"""Build model-ready arrays from raw ERA5 and IMD seasonal files.

    python scripts/preprocess.py --config configs/default.yaml --data-root /path/to/data

Normalisation statistics, the monthly climatology and the land mask are
computed from the training seasons only.
"""

from monsoonscale.cli import base_parser, config_from_args
from monsoonscale.data.preprocess import prepare_dataset


def main() -> None:
    args = base_parser(__doc__.splitlines()[1], "configs/default.yaml").parse_args()
    cfg = config_from_args(args)
    prepare_dataset(cfg)


if __name__ == "__main__":
    main()
