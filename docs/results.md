# Results

All numbers are produced by `scripts/evaluate.py`. The source files are in [`results/`](../results):

| File | Content |
|---|---|
| `benchmark_test.csv` | Benchmark metrics (reference-study definitions), with signed variants |
| `benchmark_test_with_reference.csv` | Same, preceded by the Y-Net values reported by Chandel et al. (2025) |
| `extended_metrics_test.csv` | Correlations, interannual statistics, index biases and pattern correlations |
| `index_means_test.csv` | Land-mean seasonal indices for IMD and every product |
| `regional_metrics_test.csv` | RMSE, bias, correlation and R95pTOT bias per approximate region |
| `intensity_metrics_test.csv` | Bias and RMSE by observed intensity class |
| `evaluation_metadata_test.json` | Checkpoints, counts, thresholds, IMD reference statistics |
| `representative_days_test.csv` | Days shown in Fig. 3 and how they were selected |
| `reproducibility_report.json` | Last run of `scripts/reproduce_results.py` |
| `reference/` | The original notebook's results table and training histories, kept for verification |

Test period: 40 JJAS seasons (4,880 days), 4,954 IMD land cells.

## 1. Point-wise skill

| Product | RMSE | MAE | Mean bias | Daily r | Daily pattern r | Clim. pattern r | AIMR r | AIMR SD ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Y-Net, 9 predictors | 11.81 | 6.29 | +0.08 | 0.51 | 0.55 | 0.97 | 0.76 | 0.82 |
| Y-Net, precipitation only | 12.17 | 6.36 | −0.38 | 0.47 | 0.52 | 0.96 | 0.66 | 0.80 |
| ERA5 1° + bilinear | 13.88 | 7.15 | +0.30 | 0.38 | 0.42 | 0.84 | 0.63 | 0.99 |
| ERA5 1° + bicubic | 14.57 | 7.35 | +0.35 | 0.36 | 0.40 | 0.85 | 0.63 | 1.00 |

RMSE, MAE and bias are in mm day⁻¹. AIMR is the all-India JJAS total.

The 9-predictor model has the lowest RMSE in every region (Fig. 4i):

| Region (cells) | Y-Net 9 | Y-Net tp | Bilinear | Bicubic |
|---|---:|---:|---:|---:|
| Core monsoon zone box (2,487) | 12.15 | 12.54 | 14.24 | 15.03 |
| West coast & Ghats (424) | 14.24 | 14.67 | 17.27 | 17.46 |
| Northeast (333) | 16.89 | 17.56 | 20.80 | 22.22 |
| Himalaya & hills > 1,500 m (623) | 9.85 | 10.08 | 11.17 | 11.72 |
| South peninsula (630) | 8.34 | 8.54 | 9.64 | 9.87 |
| North & northwest (403) | 10.74 | 11.02 | 12.62 | 13.52 |

The largest absolute gains are over the Western Ghats and the northeast. There, the orographic rainfall that a 1° grid cannot resolve is partly recovered from elevation, climatology and the low-level flow. Bilinear interpolation is 1.9 mm day⁻¹ too dry along the west coast and 2.6 mm day⁻¹ too wet over the northeast; the network removes most of both biases (Fig. 4e–g, j).

## 2. Benchmark table (reference-study definitions)

| Product | RMSE | MAE | Bias mean | Bias SD | Bias R95p | Bias R20 | Bias active | Bias break | AIMR | AIMR CoV % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Y-Net, 9 predictors | 11.81 | 6.29 | 0.71 | 6.24 | 53.17 | 5.27 | 1.57 | 0.62 | 869.2 | 7.52 |
| Y-Net, precipitation only | 12.17 | 6.36 | 0.88 | 7.03 | 68.58 | 6.24 | 2.03 | 0.62 | 813.9 | 7.82 |
| ERA5 1° + bilinear | 13.88 | 7.15 | 1.51 | 3.97 | 48.84 | 3.73 | 3.22 | 0.81 | 896.2 | 8.82 |
| ERA5 1° + bicubic | 14.57 | 7.35 | 1.52 | 3.30 | 50.72 | 3.66 | 3.19 | 0.84 | 902.0 | 8.78 |
| *Chandel et al. (2025), Y-Net* † | *12.41* | – | *0.83* | *7.78* | *78.27* | *6.67* | *1.3* | *1.0* | *840.6* | – |
| IMD (observed) | – | – | – | – | – | – | – | – | 859.8 | 9.24 |

† From Chandel et al. (2025), https://doi.org/10.1029/2025JD044167, for the same test seasons. RMSE and Bias R95p are stated in the paper's abstract; the other values were transcribed from the paper and should be checked against it before they are cited. The abstract also reports the paper's variants YNet_D (atmospheric predictors; RMSE 12.25 mm, R95p bias 56.52 mm) and YNet_DE (extreme-weighted loss; RMSE 11.97 mm, R95p bias 40.22 mm), which are not implemented here. The reference model uses its own predictor set, data and training run. **The rows are not a controlled comparison**, so no claim of improvement over the published models is made.

Interpretation:

- Signed biases (`benchmark_test.csv`) show that both Y-Net variants have too little day-to-day variance (Bias SD −6.2 and −7.0 mm day⁻¹). That is the main reason Bias_R95p and Bias_R20 are worse than for interpolation, which keeps more of ERA5's own variance.
- Interannual variability of the all-India total is damped by every product: CoV 7.5–8.8 % against 9.2 % observed.

## 3. Extremes and intermittency

| Product | JJAS total (mm) | Wet-day freq. | R20mm (days) | CDD (days) | CWD (days) | Rx1day (mm) | Rx5day (mm) | R95pTOT (mm) | R99pTOT (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMD (observed) | 860 | 0.46 | 13.0 | 16.6 | 13.5 | 81.0 | 172.0 | 212.3 | 68.0 |
| Y-Net, 9 predictors | 869 | 0.77 | 8.8 | 9.5 | 61.3 | 44.0 | 121.5 | 38.0 | 5.6 |
| Y-Net, precipitation only | 814 | 0.78 | 7.2 | 10.1 | 65.7 | 39.3 | 109.2 | 25.4 | 3.0 |
| ERA5 1° + bilinear | 896 | 0.68 | 11.0 | 12.2 | 40.5 | 62.0 | 148.0 | 110.6 | 31.4 |
| ERA5 1° + bicubic | 902 | 0.64 | 11.5 | 12.8 | 30.7 | 70.0 | 158.6 | 142.9 | 49.8 |

RxxpTOT thresholds are per-cell IMD wet-day percentiles from the training seasons (land means: P95 48.5 mm, P99 88.7 mm).

Pattern correlation of each index map with IMD:

| Product | Seasonal total | Wet-day freq. | R20mm | CDD | CWD | Rx1day | Rx5day | R95pTOT | R99pTOT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Y-Net, 9 predictors | 0.97 | 0.88 | 0.91 | 0.70 | 0.72 | 0.88 | 0.94 | 0.55 | 0.25 |
| Y-Net, precipitation only | 0.96 | 0.86 | 0.89 | 0.66 | 0.71 | 0.85 | 0.92 | 0.36 | 0.11 |
| ERA5 1° + bilinear | 0.84 | 0.85 | 0.85 | 0.63 | 0.71 | 0.74 | 0.78 | 0.33 | 0.18 |
| ERA5 1° + bicubic | 0.85 | 0.86 | 0.84 | 0.64 | 0.75 | 0.74 | 0.78 | 0.38 | 0.23 |

The network places extremes in the right regions (highest pattern correlations for Rx1day, Rx5day and R95pTOT) but with the wrong magnitudes. Seasonal maxima are about half the observed values, and almost no rain exceeds the observed P99 threshold. Rain on most days and dry spells that are too short follow from the same conditional-mean behaviour: when the input is uncertain, the MSE-optimal prediction is a little rain everywhere.

Errors by observed intensity class (`intensity_metrics_test.csv`; Fig. 7c):

| Observed class (mm) | Cell-days | Bias: Y-Net 9 | Bias: bilinear | RMSE: Y-Net 9 | RMSE: bilinear |
|---|---:|---:|---:|---:|---:|
| < 1 | 13,068,950 | +2.86 | +2.94 | 4.77 | 6.38 |
| 1–10 | 6,265,873 | +3.90 | +4.61 | 8.01 | 11.70 |
| 10–25 | 2,879,665 | −2.93 | −2.30 | 11.01 | 14.93 |
| 25–50 | 1,343,663 | −16.04 | −16.03 | 22.09 | 24.76 |
| 50–100 | 507,151 | −38.97 | −41.11 | 45.10 | 48.27 |
| > 100 | 110,218 | −92.84 | −100.83 | 104.73 | 112.98 |

Binned by the observation, every product shows a similar conditional bias. Part of it is the regression to the mean that any imperfect prediction shows when it is binned this way. The network lowers the RMSE in every class. Its weakness in the extremes shows up in the distribution of the predicted values and in the indices above, not in this view.

## 4. Variability

- **Seasonal cycle** (Fig. 6a): the 9-predictor model follows the observed June onset, the July–August peak and the September withdrawal closely. Land-mean monthly biases are −0.09 to +0.23 mm day⁻¹. The precipitation-only model is too dry by 0.3–0.6 mm day⁻¹ in every month, most in July. Interpolated ERA5 is too wet by about 0.4 mm day⁻¹ in July and August.
- **Interannual** (Fig. 6b, c): the correlation of all-India JJAS totals with IMD is 0.76 for the 9-predictor model, against 0.66 (precipitation only) and 0.63 (interpolation). Regional correlations are highest over the west coast and the core monsoon zone (about 0.8) and lowest over the Himalaya and the northeast (about 0.4).
- **Wet and dry monsoons** (Fig. 6d–i): composites of the 5 wet and 8 dry test seasons have pattern correlations of 0.57 and 0.54 with IMD for the 9-predictor model, against 0.38 and 0.41 for interpolation.
- **Active and break spells** (benchmark table): the mean absolute composite bias on active days is 1.57 mm day⁻¹ for the 9-predictor model and 3.22 for interpolation; on break days it is 0.62 and 0.81.

## 5. Spatial structure (Fig. 8)

- **Power spectra:** relative to IMD, the 9-predictor model carries about 170 times (10^2.2) less power at a wavelength of 200 km and about 18,000 times (10^4.3) less at 100 km. Bilinear interpolation carries about 4 times (10^0.6) and 1,100 times (10^3.1) less. Interpolation of a 1° field also adds a spurious peak near 100 km, the coarse grid spacing.
- **Correlation against distance:** the correlation of IMD daily rainfall between cells drops below 0.2 at a separation of about 300 km. For Y-Net this happens only at about 600 km, and for bilinear interpolation at about 500 km. Both are spatially over-coherent, the network most.
- **Co-occurrence of extremes:** when one cell exceeds its P95, the probability that a cell within 50 km also does is 0.53 in IMD, 0.80 in the Y-Net output and 0.76 for bilinear interpolation. Extremes in the network output occur less often, and when they do they cover areas that are too large and too uniform.
- **Daily pattern correlation:** median 0.56 (Y-Net, 9 predictors) against 0.41 (bilinear).

## 6. What this means

The network is a clear improvement for the *expected* rainfall field: climatology, regional biases, daily and interannual variability. It should not be used to study extremes or dry spells. Plausible next steps:

1. stochastic or generative downscaling (diffusion models, GANs, or a residual model on top of Y-Net) that samples realistic small-scale variability;
2. loss functions sensitive to extremes and intermittency (quantile, Tweedie or Bernoulli–gamma likelihoods, spectral penalties);
3. repeated training runs with different seeds and block-bootstrap confidence intervals over seasons, so that differences between models can be tested;
4. spatial cross-validation with held-out regions, to test transfer to areas outside the training domain.
