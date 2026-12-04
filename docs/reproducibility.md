# Reproducibility

This page records what was re-run, what was compared, and with what result. The latest run is in [`results/reproducibility_report.json`](../results/reproducibility_report.json).

## Environment of the verification run

| | |
|---|---|
| Python | 3.12.16 |
| PyTorch | 2.14.1 (CUDA 13.0 build, used on the **CPU**) |
| NumPy / pandas / xarray | 2.5.5 / 3.1.2 / 2026.9.0 |
| matplotlib / cartopy / cmocean | 3.11.2 / 0.26.0 / 3.0.3 |
| Platform | Linux, aarch64 (NVIDIA DGX Spark) |
| Device | CPU for all verification runs. The GPU was busy with other jobs during this work. |

Python 3.10 is part of the CI matrix but was not tested locally.

## Full reproduction from raw data

```bash
export MONSOONSCALE_DATA_ROOT=/path/to/downscaling_project_data
python scripts/reproduce_results.py --rebuild --recompute --figures \
       --reference-prepared /path/to/original/prepared \
       --prepared-dir outputs/fresh/prepared --output-dir outputs/fresh --device cpu
```

This command:

1. reads the raw ERA5 and IMD NetCDF files and writes new prepared arrays;
2. compares them byte by byte with the arrays produced by the original research code;
3. reloads the two trained checkpoints, predicts all 4,880 test days, and computes the interpolation baselines and every table;
4. compares the benchmark with the table written by the original notebook (`results/reference/original_notebook_results_test.csv`);
5. redraws Figures 1–8.

### Results of the last run (4 December 2026)

| Check | Result |
|---|---|
| Prepared arrays (`X`, `y`, `month`, `dates` per split, `clim_mm`, `clim_norm`, `elev_norm`, `mask`) and `norm_stats.json` | **identical**, 17 of 17 |
| Predictions, two independent CPU runs | bit-for-bit identical |
| Benchmark against the original notebook | **PASS**, max \|difference\| 0.0207 |
| Result tables after code clean-up (re-evaluated from cached predictions) | byte-identical CSV and JSON |
| Figures | all 9 rendered |
| Wall time | 6 min 36 s, including interpreter start-up (preprocessing 39 s, inference about 2 min 25 s per Y-Net model, tables 18 s, figures about 40 s) |
| Peak memory | 3.0 GB |

### Benchmark differences

Largest absolute differences from the original notebook table:

| Metric | Y-Net, 9 predictors | Y-Net, precipitation only | ERA5 + bilinear |
|---|---:|---:|---:|
| RMSE | 1.4 × 10⁻⁵ | 4 × 10⁻⁶ | 0 |
| Bias_R95p | 2.5 × 10⁻³ | 1.6 × 10⁻³ | 0 |
| AIMR_mean (≈ 870 mm) | 0.021 | 0.015 | 0 |
| All other metrics | < 4 × 10⁻⁴ | < 3 × 10⁻⁴ | 0 |

The interpolation baseline matches exactly. The small differences for the networks come from floating-point summation order: the original evaluation ran on the GPU and this one on the CPU. The largest differences appear in seasonal totals summed over 122 days. The pass criterion is |difference| ≤ 0.01 + 10⁻⁴ × |reference| for every value (`benchmark_tolerance` in `configs/evaluation.yaml`).

## What was not reproduced

- **Training.** The reference checkpoints were trained on the GPU with the original research code. They were not retrained here, because the shared GPU was occupied by other processes for the whole session. The trainer was checked on synthetic data (training, checkpointing, resume with optimizer state; `tests/test_smoke.py`).
- **Exact weights from a new run.** A new training run with seed 42 will not reproduce the original weights bit for bit. The original model code re-created four layers inside a loop, which changed the random initialisation sequence (the trained weights and outputs are unaffected), and the 9-predictor run was resumed without optimizer state. Expect validation RMSE close to, but not equal to, the reference values. GPU training is also not bit-deterministic unless `training.deterministic: true` is set.

## Tests and linting

```bash
pytest            # 30 passed in about 19 s on the CPU
ruff check .      # all checks passed
```

| File | What it checks |
|---|---|
| `tests/test_model.py` | Output shapes; 2,237,272 parameters; identical outputs to the original `ynet.py` with the same weights; checkpoint round trip; architecture inferred from weights |
| `tests/test_data.py` | Config inheritance, `_replace` and environment variables; splits complete for 1940–2025 and disjoint; normalisation fitted on training seasons only; ERA5 day D−1 aligned with IMD day D; prepared array shapes and dtypes |
| `tests/test_metrics.py` | RMSE, MAE, bias and correlations; errors by intensity class; seasonal indices (spells never cross seasons); percentile thresholds and RxxpTOT; benchmark row for a perfect prediction; active and break spells; wet and dry seasons; power spectrum of a field with a known wavelength; great-circle distance |
| `tests/test_smoke.py` | Train → evaluate → predict on synthetic data through the scripts, and resume |

All tests use small constructed arrays or a synthetic archive generated on the fly, so they need no data. The real-data checks are the full reproduction above.

## Synthetic end-to-end run (what CI executes)

```bash
python scripts/reproduce_results.py --synthetic    # about 12 s on a CPU
python examples/quickstart_synthetic.py            # about 20 s
```

`.github/workflows/tests.yml` installs CPU-only PyTorch on Python 3.10 and 3.12, then runs `ruff check`, `pytest` and the synthetic pipeline.

## Determinism controls

- Seed 42 for Python, NumPy and PyTorch, and a seeded generator for the training `DataLoader` (`monsoonscale.utils.reproducibility.set_seed`).
- `training.deterministic: true` turns on deterministic cuDNN and `torch.use_deterministic_algorithms`.
- Each training run writes its resolved configuration (`<run>_config.json`) and history (`<run>_history.json`) next to its checkpoints. Each checkpoint stores the input variable names and channel indices, the model sizes, the epoch and the validation loss.
- `norm_stats.json` records the seasons the statistics were fitted on.

## Practical notes

- **Cartopy** downloads Natural Earth coastlines on first use and caches them. Figures need network access once.
- **PROJ** must find its data directory. If you mix a virtual environment with a conda installation and see "Valid PROJ data directory not found", set `PROJ_DATA` to the conda environment's `share/proj`.
- **Paths.** Configuration paths are relative to the repository root, so the scripts can be run from any working directory.
