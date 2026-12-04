# Methodology

This document describes exactly what the code does. Every number here comes from the configuration files or from the data, not from expectations.

## 1. Domain and grids

| Grid | Coordinates (centres) | Size | Source |
|---|---|---|---|
| Coarse (predictors) | lat 6°–39°N, lon 66°–101°E, every 1° | 34 × 36 | ERA5 values at whole-degree points of the native 0.25° grid |
| Fine (target) | lat 5.5°–39.25°N, lon 65.5°–101.25°E, every 0.25° | 136 × 144 | IMD 0.25° grid, padded from 129 × 135 |

The fine grid is four times the coarse grid in each direction. IMD stores ocean, padding and missing cells as 0. The **domain mask** marks a cell valid if IMD reports rain > 0 on at least one day of the 40 **training** seasons. That gives 4,954 cells. Deriving the mask from all seasons from 1941 to 2020 gives exactly the same cells (checked).

## 2. Temporal alignment

ERA5 daily values are means or totals over 00–23 UTC. IMD assigns to date *D* the rain gauge accumulation of the observation day around 08:30 IST (03 UTC). To choose the pairing, the original exploration notebook correlated central-India box means (18–28°N, 74–86°E) of ERA5 and IMD daily rainfall over the 1990–2010 seasons:

| ERA5 day | r with IMD day D |
|---|---:|
| D − 1 | **0.924** |
| D | 0.847 |
| D + 1 | 0.585 |

MonsoonScale therefore pairs ERA5 day *D − 1* with IMD day *D* (`era5_lag_days: 1`). The ERA5 files run from 31 May to 1 October, and elements 0–121 (31 May–29 Sep) are matched to IMD 1 Jun–30 Sep. This diagnostic used input data only, not model skill. Its period overlaps test seasons; this choice was made once and was not tuned further.

## 3. Splits

The record (1940–2025) is split by whole seasons, so no day of a test season is ever seen in training:

- **train (40):** 1941–44, 1949, 1950, 1956, 1962, 1964, 1969, 1971, 1973, 1974, 1977, 1979, 1981, 1983, 1985, 1987, 1988, 1990, 1991, 1993, 1994, 1996, 1998, 1999, 2001, 2002, 2004, 2006, 2010–2015, 2018–2020
- **test (40):** 1945–48, 1951–55, 1957–61, 1963, 1965–68, 1970, 1972, 1975, 1976, 1978, 1980, 1982, 1984, 1986, 1989, 1992, 1995, 1997, 2000, 2003, 2005, 2007–2009, 2016, 2017
- **validation (6):** 1940, 2021–2025 (used to select the checkpoint)

The train/test interleaving follows Chandel et al. (2025; https://doi.org/10.1029/2025JD044167). Because the years are interleaved, training and test seasons share decadal climate states. That is appropriate for testing downscaling skill on unseen weather, but it does not test extrapolation to a different climate.

## 4. Preprocessing (`monsoonscale.data.preprocess`)

1. Load the nine predictors for each season and stack them as `(T, 9, 34, 36)` float32, channel 0 = `tp`.
2. Load IMD targets `(T, 136, 144)` in mm day⁻¹.
3. **Fit on training seasons only.** For each non-precipitation variable, take the mean and standard deviation pooled over all training days and grid points.
4. Scale: `tp → log1p(max(tp, 0)) / 5` (a fixed transform, nothing fitted); others → z-scores.
5. Monthly rainfall climatology (June–September) from the training-season IMD data, scaled as `log1p(·) / 5`.
6. Elevation: ETOPO 2022 60″ surface elevation averaged to each 0.25° cell, weighted by cos(lat). Ocean pixels are set to 0 before averaging, then scaled as `log1p(m) / 10`.
7. Write the arrays together with `norm_stats.json` (including the years the statistics were fitted on), `grid.npz` and `splits.json`.

Nothing derived from validation or test seasons enters any fitted or static quantity.

## 5. Model (`monsoonscale.models.ynet`)

Y-Net (Liu, Ganguly & Dy, 2020) with the layer sizes of Chandel et al. (2025), shown in Fig. 2:

- **Encoder:** 15 blocks of [conv 3×3 → ReLU → conv 3×3 → ReLU], 64 channels, stride 1. All blocks work on the 34 × 36 grid; there is no pooling.
- **Decoder:** 15 blocks of [transposed conv 3×3 (stride 1) → ReLU → conv 3×3]. Decoder block *k* adds the output of encoder block 13 − *k* (14 additive skip connections), followed by ReLU.
- **Upsampling:** conv 3×3 (64 → 35) → ReLU → bilinear ×4 → conv 3×3 (35 → 35) → ReLU.
- **Fusion:** concatenate the 35 feature maps with the bilinearly upsampled input precipitation, the scaled elevation and that month's scaled climatology (38 channels), then conv 3×3 (38 → 64) → ReLU → conv 1×1 (64 → 1).
- **Output:** rainfall in mm day⁻¹. There is no output activation; negative values are clipped to 0 at inference and for validation.

The 9-predictor model has 2,237,272 trainable parameters. Elevation and climatology are stored as non-trainable buffers, so a checkpoint carries its static inputs with it.

## 6. Training (`monsoonscale.training`)

| Setting | Value |
|---|---|
| Loss | MSE over valid land cells (mm² day⁻²) |
| Optimiser | Adam, learning rate 1 × 10⁻⁴, PyTorch default betas |
| Batch | 15 days, shuffled each epoch with a generator seeded at 42 |
| Epochs | 30 |
| Selection | checkpoint with the lowest validation MSE (predictions clipped at 0) |
| Hardware (reference runs) | NVIDIA GB10, about 18 s per epoch |

**History of the reference checkpoints.**

- `ynet_tp`: trained for 30 epochs; best at epoch 30, validation RMSE 13.23 mm day⁻¹.
- `ynet_lean9`: trained for 30 epochs (best at epoch 30, 12.85). It was then resumed from that checkpoint for 20 more epochs. The checkpoint had no optimizer state, so Adam restarted. The best validation RMSE of the extended run is at epoch 33 (12.848 against 12.851 at epoch 30), and that checkpoint is the one evaluated.

Both validation histories are in [`results/reference/`](../results/reference). The package trainer saves optimizer state in every checkpoint, so a resumed run continues exactly where it stopped.

## 7. Evaluation (`monsoonscale.evaluation`)

All metrics use the same 4,954 land cells, the 40 test seasons (4,880 days), and unweighted means over cells (every cell is 0.25° × 0.25°).

### Baselines

- **ERA5 1° + bilinear:** ERA5 precipitation (the network's channel 0, transformed back to mm day⁻¹), upsampled ×4 with `torch.nn.functional.interpolate(mode="bilinear", align_corners=False)` and clipped at 0. This is the same operator the network uses internally.
- **ERA5 1° + bicubic:** the same with `mode="bicubic"`.
- **Y-Net, precipitation only:** the same architecture with `tp` as the only predictor.

### Benchmark metrics (reference-study definitions)

| Metric | Definition |
|---|---|
| RMSE, MAE | per-cell over time, then the mean over cells |
| Bias_mean | mean over cells of \|mean(pred) − mean(obs)\| |
| Bias_SD | mean over cells of \|SD(pred) − SD(obs)\| of daily values |
| Bias_R95p | mean over cells of \|R95pTOT(pred) − R95pTOT(obs)\|. Each product uses **its own** 95th percentile of wet days (≥ 1 mm) over the test period as its threshold. |
| Bias_R20 | mean over cells of \|R20mm(pred) − R20mm(obs)\|, in days per season |
| Bias_active / Bias_break | mean over cells of \|composite(pred) − composite(obs)\| on active and break days |
| AIMR_mean, AIMR_COV% | all-India JJAS total (the sum over days of the land-mean daily rain), its mean over seasons and its coefficient of variation |

**Active and break days** are found from *observed* rainfall only. The daily mean over land cells in the core-monsoon-zone box (18–28°N, 65–88°E; 2,684 cells) is standardised over the test period. Spells of at least 3 days above +1 SD are active days (549) and spells below −1 SD are break days (857). The same days are used to composite every product. The box approximates the stepped polygon of Rajeevan et al. (2010).

### Extended diagnostics

| Group | Quantities |
|---|---|
| Correlation | daily temporal r per cell (mean over cells); daily spatial pattern r (mean over days); pattern r of the mean JJAS field |
| Seasonal indices | wet-day frequency (≥ 1 mm), R20mm (> 20 mm), CDD (longest run < 1 mm), CWD (longest run ≥ 1 mm), Rx1day, Rx5day, R95pTOT, R99pTOT. All are computed per JJAS season and then averaged over the 40 test seasons; spells and 5-day sums never cross seasons. |
| Extreme thresholds | **Reference period = the 40 training seasons.** Wet day = ≥ 1 mm. Per cell, the 95th and 99th percentiles of IMD wet-day rainfall (land means 48.5 and 88.7 mm). RxxpTOT = the seasonal sum of daily rain exceeding the threshold, using the same IMD thresholds for every product. |
| Variability | mean seasonal cycle; all-India and regional interannual correlation; per-cell interannual correlation of JJAS totals; composites of the JJAS anomaly for seasons with all-India totals beyond ±1 SD (5 wet and 8 dry test seasons) |
| Distribution | probability density of all land cell-days; quantile–quantile plot (P50–P99.99); bias and RMSE by observed intensity class (< 1, 1–10, 10–25, 25–50, 50–100, > 100 mm); exceedance frequency |
| Spatial structure | radial power spectrum on the largest all-land rectangle (18.2–27.5°N, 72.8–83.8°E; 38 × 45 cells; Hann window; days with all-India mean ≥ 1 mm); correlation of daily rainfall against great-circle distance for 1,200 randomly chosen cells (same cells for every product, seed 42); the same for P(exceedance of the training-season P95 at cell *j* \| exceedance at cell *i*) |
| Regions | approximate boxes, assigned in order: Himalaya and hills (elevation > 1,500 m), Northeast (≥ 89°E), West coast and Ghats (8–21°N, ≤ 76°E), core monsoon zone box, South peninsula (< 18°N), North and northwest (> 28°N), other |

### Representative days (Fig. 3)

Test days are ranked by observed all-India (land-mean) rainfall. The figure shows the days closest to the 5th percentile (*dry*, 18 Jun 1947, 2.0 mm day⁻¹), the median (*moderate*, 13 Jul 1997, 7.0), the 95th percentile (*heavy*, 22 Aug 1975, 12.4) and the maximum (*extreme*, 5 Jul 1959, 19.2). The selection is written to `results/representative_days_test.csv`.

## 8. Reproducibility controls

- One seed (42) for Python, NumPy and PyTorch, plus a seeded DataLoader generator. Deterministic cuDNN can be switched on with `training.deterministic: true`.
- Device selection: `auto`, `cpu`, `cuda` or `mps`. Inference on a CPU and on a GPU agrees to about 10⁻⁵ in the per-cell metrics and to 0.02 mm in seasonal totals.
- Every run writes its resolved configuration next to its checkpoints (`<run>_config.json`).
