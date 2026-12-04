"""Shared command-line options for the scripts in ``scripts/``."""

from __future__ import annotations

import argparse

from monsoonscale.config import load_config
from monsoonscale.utils.logging import setup_logging

_PATH_OPTIONS = {
    "data_root": "root of the raw data tree (overrides MONSOONSCALE_DATA_ROOT)",
    "prepared_dir": "directory for prepared arrays",
    "checkpoint_dir": "directory for model checkpoints",
    "output_dir": "directory for predictions and logs",
    "results_dir": "directory for result tables",
    "figures_dir": "directory for figures",
}


def base_parser(description: str, default_config: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=default_config, help=f"YAML config (default: {default_config})")
    for key, text in _PATH_OPTIONS.items():
        parser.add_argument(f"--{key.replace('_', '-')}", dest=key, default=None, help=text)
    parser.add_argument("--device", default=None, help="auto | cpu | cuda | mps")
    parser.add_argument("--log-level", default=None, help="DEBUG | INFO | WARNING")
    return parser


def config_from_args(args: argparse.Namespace, extra: dict | None = None) -> dict:
    """Load ``args.config`` with path/device overrides from the command line."""
    overrides: dict = {"paths": {}, "runtime": {}}
    for key in _PATH_OPTIONS:
        if getattr(args, key, None):
            overrides["paths"][key] = getattr(args, key)
    # paths defined as "{data_root}/..." follow a new --data-root automatically
    if getattr(args, "device", None):
        overrides["runtime"]["device"] = args.device
    if getattr(args, "log_level", None):
        overrides["runtime"]["log_level"] = args.log_level
    if extra:
        for k, v in extra.items():
            overrides[k] = {**overrides.get(k, {}), **v} if isinstance(v, dict) else v
    cfg = load_config(args.config, overrides)
    setup_logging(cfg["runtime"].get("log_level", "INFO"))
    return cfg
