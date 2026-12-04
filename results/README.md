# Results

Tables written by `scripts/evaluate.py` and `scripts/reproduce_results.py` for the **40 test seasons** (4,880 days, 4,954 IMD land cells). Definitions: [`docs/methodology.md`](../docs/methodology.md). Discussion: [`docs/results.md`](../docs/results.md).

| File | Content | Units |
|---|---|---|
| `benchmark_test.csv` | RMSE, MAE and the reference-study bias metrics, with signed variants (`*_signed`) | mm day⁻¹; Bias_R95p in mm season⁻¹; Bias_R20 in days; AIMR in mm; COV in % |
| `benchmark_test_with_reference.csv` | The same metrics, preceded by the Y-Net values reported by Chandel et al. (2025), doi:10.1029/2025JD044167 (RMSE and Bias_R95p from the abstract; the rest transcribed, check against the paper) | as above |
| `extended_metrics_test.csv` | Correlations, interannual statistics, and the bias (`*_bias`) and pattern correlation (`*_pcorr`) of each seasonal index | mixed; see column names |
| `index_means_test.csv` | Land-mean seasonal indices for IMD and every product | mm, days or fraction |
| `regional_metrics_test.csv` | RMSE, mean bias, temporal correlation and R95pTOT bias per approximate region | mm day⁻¹; R95pTOT in mm |
| `intensity_metrics_test.csv` | Bias and RMSE by observed intensity class (lower bound in mm) | mm day⁻¹ |
| `representative_days_test.csv` | The four days shown in Fig. 3 and the rule that chose them | mm day⁻¹ |
| `evaluation_metadata_test.json` | Test seasons, cell and day counts, active/break day counts, checkpoints (epoch, inputs, validation RMSE), extreme thresholds | – |
| `reproducibility_report.json` | Software versions and the outcome of the last full reproduction | – |
| `reference/original_notebook_results_test.csv` | Benchmark table produced by the original research code, used as the reproduction target | as `benchmark_test.csv` |
| `reference/*_training_history.json` | Per-epoch training and validation losses of the two reference checkpoints | mm² day⁻² |

Product names: `ynet_lean9` = Y-Net with nine ERA5 predictors (primary model), `ynet_tp` = Y-Net with precipitation only, `ERA5_1deg_bilinear` / `ERA5_1deg_bicubic` = ERA5 1° precipitation interpolated to 0.25°.
