#!/usr/bin/env python
"""Reproduce the benchmark from raw data and verify it against the original notebook results.

Real data (needs the archive described in data/README.md and the trained checkpoints):

    export MONSOONSCALE_DATA_ROOT=/path/to/downscaling_project_data
    python scripts/reproduce_results.py                 # preprocess (if needed), evaluate, verify
    python scripts/reproduce_results.py --figures       # ... and redraw every figure
    python scripts/reproduce_results.py --reference-prepared /path/to/original/prepared   # bit-for-bit check

Synthetic smoke run (no data needed, CPU, about a minute; results are NOT scientific):

    python scripts/reproduce_results.py --synthetic

Writes results/reproducibility_report.json (real data) or outputs/synthetic/... (synthetic).
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from monsoonscale import __version__
from monsoonscale.cli import base_parser, config_from_args
from monsoonscale.data.preprocess import prepare_dataset
from monsoonscale.evaluation.benchmark import BENCHMARK_COLUMNS
from monsoonscale.evaluation.pipeline import compare_with_reference, run_evaluation
from monsoonscale.utils.io import save_json
from monsoonscale.utils.logging import get_logger

log = get_logger("reproduce")
REPO = Path(__file__).resolve().parents[1]
PREPARED_FILES = ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test", "month_train", "month_val",
                  "month_test", "dates_train", "dates_val", "dates_test", "clim_mm", "clim_norm", "elev_norm", "mask"]


def compare_prepared(new_dir: Path, ref_dir: Path) -> dict[str, bool]:
    """Bit-for-bit comparison of two prepared directories."""
    out = {}
    for name in PREPARED_FILES:
        a, b = np.load(new_dir / f"{name}.npy"), np.load(ref_dir / f"{name}.npy")
        out[name] = bool(a.shape == b.shape and np.array_equal(a, b))
    a = json.loads((new_dir / "norm_stats.json").read_text())["stats"]
    b = json.loads((ref_dir / "norm_stats.json").read_text())["stats"]
    out["norm_stats.json"] = a == b
    return out


def run_synthetic(args) -> None:
    from monsoonscale.config import load_config
    from monsoonscale.data.synthetic import make_synthetic_archive
    from monsoonscale.training import train
    from monsoonscale.utils.logging import setup_logging

    setup_logging("INFO")
    cfg = load_config(REPO / "configs" / "synthetic.yaml")
    years = sorted({y for ys in cfg["splits"].values() for y in ys})
    s = cfg["synthetic"]
    log.info("1/4 writing synthetic archive to %s", cfg["paths"]["data_root"])
    make_synthetic_archive(cfg["paths"]["data_root"], years, n_lat=s["n_lat"], n_lon=s["n_lon"], seed=s["seed"])
    log.info("2/4 preprocessing")
    prepare_dataset(cfg)
    log.info("3/4 training (%d epochs, tiny model)", cfg["training"]["epochs"])
    train(cfg)
    log.info("4/4 evaluating")
    tables = run_evaluation(cfg, recompute=True)
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 160):
        print(tables["benchmark"][BENCHMARK_COLUMNS])
    print("\nSynthetic pipeline completed. These numbers describe random fields, not rainfall.")


def main() -> None:
    parser = base_parser("Reproduce and verify the benchmark.", "configs/evaluation.yaml")
    parser.add_argument("--synthetic", action="store_true", help="run the full pipeline on synthetic data")
    parser.add_argument("--rebuild", action="store_true", help="re-run preprocessing even if arrays exist")
    parser.add_argument("--recompute", action="store_true", help="re-run inference even if predictions exist")
    parser.add_argument("--figures", action="store_true", help="also redraw all figures")
    parser.add_argument("--reference-prepared", default=None, help="original prepared/ directory to compare with")
    parser.add_argument("--reference-results",
                        default=str(REPO / "results/reference/original_notebook_results_test.csv"))
    args = parser.parse_args()
    if args.synthetic:
        run_synthetic(args)
        return

    cfg = config_from_args(args)
    t0 = time.time()
    report: dict = {"monsoonscale_version": __version__, "python": sys.version.split()[0],
                    "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(),
                    "device": cfg["runtime"].get("device", "auto")}

    prepared = Path(cfg["paths"]["prepared_dir"])
    if args.rebuild or not (prepared / "X_test.npy").exists() or not (prepared / "grid.npz").exists():
        log.info("step 1: preprocessing raw files into %s", prepared)
        prepare_dataset(cfg)
        report["preprocessing"] = "rebuilt"
    else:
        log.info("step 1: using existing prepared arrays in %s", prepared)
        report["preprocessing"] = "existing"
    if args.reference_prepared:
        same = compare_prepared(prepared, Path(args.reference_prepared))
        report["prepared_identical_to_reference"] = same
        log.info("prepared arrays identical to reference: %s", all(same.values()))

    log.info("step 2: evaluation")
    tables = run_evaluation(cfg, recompute=args.recompute)
    tol = cfg["benchmark_tolerance"]
    diff = compare_with_reference(tables["benchmark"], args.reference_results, float(tol["absolute"]),
                                  float(tol.get("relative", 0.0)))
    ref_path = Path(args.reference_results).resolve()
    report["benchmark_vs_original_notebook"] = {
        "reference": str(ref_path.relative_to(REPO)) if ref_path.is_relative_to(REPO) else ref_path.name,
        "tolerance": tol,
        "max_abs_diff": diff.attrs["max_abs_diff"],
        "within_tolerance": diff.attrs["within_tolerance"],
        "abs_diff": diff.round(6).to_dict(orient="index"),
    }
    log.info("benchmark vs original notebook: max |diff| = %.4f -> %s", diff.attrs["max_abs_diff"],
             "PASS" if diff.attrs["within_tolerance"] else "FAIL")

    if args.figures:
        from monsoonscale.evaluation.pipeline import load_evaluation_data
        from monsoonscale.visualization.figures import make_all_figures

        log.info("step 3: figures")
        report["figures"] = sorted(make_all_figures(load_evaluation_data(cfg), cfg))

    report["elapsed_seconds"] = round(time.time() - t0, 1)
    save_json(report, Path(cfg["paths"]["results_dir"]) / "reproducibility_report.json")
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 160):
        print(tables["benchmark"][BENCHMARK_COLUMNS])
    print(f"\nBenchmark reproduction: {'PASS' if diff.attrs['within_tolerance'] else 'FAIL'} "
          f"(max |difference| {diff.attrs['max_abs_diff']:.4f})")
    if not diff.attrs["within_tolerance"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
