# MonsoonScale

**Deep-learning downscaling of Indian summer monsoon rainfall, evaluated for skill, extremes, variability and spatial structure.**

[Project website and research summary](https://drought-johndoe.github.io/monsoonscale.html) · [Full results](docs/results.md) · [MIT license](LICENSE)

![Python 3.12 (tested)](https://img.shields.io/badge/python-3.12%20tested-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)
![tests](https://github.com/Drought-JohnDoe/MonsoonScale/actions/workflows/tests.yml/badge.svg)

MonsoonScale maps daily ERA5 reanalysis predictors on a 1° grid to daily rainfall on the 0.25° grid of the India Meteorological Department (IMD) gridded rainfall analysis. The network is a re-implementation of **Y-Net** ([Liu, Ganguly & Dy, 2020](#references)), and the experimental design is inspired by and follows [Chandel et al. (2025)](#relation-to-chandel-et-al-2025). It is trained on 40 monsoon seasons (June–September) and tested on 40 different seasons between 1945 and 2017.

The evaluation goes beyond point-wise error. It covers the rainfall extremes, wet and dry spells, the seasonal cycle and year-to-year variability, and the spatial texture of the fields. Those are the properties that hydrological, agricultural and risk applications depend on.

<p align="center">
  <img src="figures/overview_comparison.png" alt="ERA5 1°, bilinear interpolation, Y-Net and IMD daily rainfall on 22 August 1975" width="100%">
  <br><sub>A heavy-rainfall day from the test period (22 Aug 1975, the 95th percentile of all-India daily rainfall). The left panel is the coarse ERA5 input. The right panel is the IMD analysis the model is trained to reproduce.</sub>
</p>

---

## Why this problem

Global reanalyses and climate models describe the monsoon on grids of about 25–100 km. Flood forecasting, crop modelling and drought assessment need rainfall at the scale of river basins and districts, and they depend most on the **heavy-rain days, dry spells and spatial clustering** that coarse grids smooth out.

Statistical downscaling with deep networks can lower the mean-squared error against observations. But a model that minimises squared error learns the *conditional mean*. Its output can score well on RMSE while drizzling every day and missing the intense, localised rainfall that matters most. A downscaling model should therefore be judged on:

- **point-wise skill:** RMSE, MAE, bias and correlation;
- **extremes:** R95pTOT, R99pTOT, Rx1day and Rx5day;
- **occurrence and spells:** wet-day frequency, consecutive dry days (CDD) and consecutive wet days (CWD);
- **variability:** the seasonal cycle, active and break spells, and interannual and regional variability;
- **spatial structure:** power spectra, correlation decay with distance, and how often extremes co-occur.

MonsoonScale implements all of these on the same land mask, test seasons and thresholds for every product.

## Main findings (40 test seasons, 4,880 days, 4,954 land cells)

| | Y-Net, 9 predictors | ERA5 1° + bilinear | IMD (observed) |
|---|---:|---:|---:|
| RMSE (mm day⁻¹) | **11.81** | 13.88 | – |
| Daily correlation (mean over cells) | **0.51** | 0.38 | – |
| Interannual r of all-India JJAS total | **0.76** | 0.63 | – |
| Wet-day frequency (≥ 1 mm) | 0.77 | 0.68 | 0.46 |
| Rx1day (mm) | 44.0 | 62.0 | 81.0 |
| R95pTOT (mm season⁻¹) | 38.0 | 110.6 | 212.3 |

1. **Point-wise skill improves.** The 9-predictor Y-Net lowers RMSE relative to bilinear interpolation of ERA5 precipitation at 99 % of land cells (−2.08 mm day⁻¹ on average). It also raises daily and interannual correlation in every analysis region shown in Figs. 4 and 6. The extra circulation and thermodynamic predictors are worth 0.36 mm day⁻¹ of RMSE over the precipitation-only model.
2. **Extremes and intermittency degrade.** Trained on mean-squared error, Y-Net drizzles on 77 % of days, against 46 % observed. It shrinks Rx1day to about half its observed value and keeps less than a fifth of the R95pTOT rainfall. Plain interpolation keeps more of the extreme tail than the network does.
3. **The fields are too smooth.** At a wavelength of 200 km, the network output carries about 170 times less spectral power than IMD, and about 18,000 times less at 100 km. Interpolation carries about 4 times and 1,100 times less. The network's rainfall also stays correlated over longer distances than observed (Fig. 8). The large-scale pattern is right, but the small-scale texture is not.

These results are consistent with the behaviour expected of deterministic regression downscaling. They motivate the next step: probabilistic or generative models, or loss functions that target extremes. The full tables are in [`docs/results.md`](docs/results.md).

## Method in brief

<p align="center">
  <img src="figures/fig02_architecture.png" alt="Y-Net architecture diagram" width="100%">
</p>

| Component | Implementation |
|---|---|
| Target | IMD gridded daily rainfall (Pai et al., 2014), 0.25°, 1 June–30 September, 136 × 144 grid, 4,954 valid land cells |
| Predictors | ERA5 daily fields at 1° (34 × 36): precipitation, 2 m temperature, mean sea-level pressure, 10 m, 850 hPa and 500 hPa winds ([details](#predictors)) |
| Static inputs | Elevation (ETOPO 2022, 0.25° cell means) and the June–September rainfall climatology from the training seasons |
| Alignment | ERA5 day D−1 (00–23 UTC) is paired with IMD day D ([why](docs/methodology.md#2-temporal-alignment)) |
| Network | Y-Net: 15 encoder and 15 decoder blocks on the coarse grid, joined by additive skip connections; bilinear ×4 upsampling, then fusion with upsampled precipitation, elevation and climatology. 2.24 M parameters. |
| Training | Masked MSE over land cells; Adam, learning rate 10⁻⁴, batch 15, seed 42. The checkpoint with the lowest validation MSE is kept. |
| Splits | Interleaved years: 40 training and 40 test seasons from 1941–2020; validation 1940 and 2021–2025 ([list](configs/default.yaml)) |
| No leakage | Normalisation statistics, the climatology input, the land mask and the percentile thresholds for extremes all come from the **training seasons only** |

### Predictors

| Channel | Variable | Level | Units | Daily aggregation | Scaling |
|---|---|---|---|---|---|
| 0 | `tp` total precipitation | surface | mm day⁻¹ | sum of hourly totals, 00–23 UTC | log1p(x)/5 (fixed) |
| 1 | `t2m` temperature | 2 m | °C | mean of 24 hourly values | z-score (training seasons) |
| 2 | `msl` mean sea-level pressure | surface | Pa | mean of 24 hourly values | z-score |
| 3–4 | `u10`, `v10` wind | 10 m | m s⁻¹ | mean of 24 hourly values | z-score |
| 5–6 | `u850`, `v850` wind | 850 hPa | m s⁻¹ | mean of 00/06/12/18 UTC | z-score |
| 7–8 | `u500`, `v500` wind | 500 hPa | m s⁻¹ | mean of 00/06/12/18 UTC | z-score |

Data sources, acquisition and file formats are documented in [`data/README.md`](data/README.md).

## Relation to Chandel et al. (2025)

This project is inspired by, and builds directly on, **Chandel, Banerjee, Karmakar & Ghosh (2025)**, *Deep learning based statistical downscaling for enhanced representation of Indian monsoon rainfall with subseasonal variability and extremes* ([doi:10.1029/2025JD044167](https://doi.org/10.1029/2025JD044167)). That study found that a standard Y-Net captures Indian summer monsoon rainfall less well than global downscaling tasks, particularly for extremes and intraseasonal variability. It proposed two variants: **YNet_D**, which adds atmospheric variables as inputs, and **YNet_DE**, which prioritises extreme rainfall with a weighted loss.

What MonsoonScale takes from that work:

- the Y-Net configuration: 15 encoder and 15 decoder blocks, 64 and 35 feature channels, ×4 upsampling, and fusion with elevation and climatology;
- the interleaved split into 40 training and 40 test seasons;
- the benchmark metrics: RMSE, biases of the mean, of the standard deviation, of R95p and of R20mm, active- and break-spell composites, and the all-India seasonal mean and coefficient of variation;
- the idea of adding atmospheric predictors to precipitation, as in YNet_D. The 9-predictor model here uses eight atmospheric fields plus precipitation; this set is our own choice and is not claimed to match the paper's.

What is different: MonsoonScale is an **independent re-implementation**, not the authors' code. Its ERA5 fields were assembled from public mirrors (see [`data/README.md`](data/README.md)), its models were trained separately, and it adds leakage checks, interpolation baselines and an extended evaluation of extremes, spells, variability and spatial structure. YNet_DE is not implemented. Numbers from the paper are therefore shown for context only. The paper's abstract reports an RMSE of 12.41, 12.25 and 11.97 mm and an R95p bias of 78.27, 56.52 and 40.22 mm for YNet, YNet_D and YNet_DE.

**If you use this repository, please cite Chandel et al. (2025) as well** (see [References](#references)).

## Installation

```bash
git clone https://github.com/Drought-JohnDoe/MonsoonScale.git
cd MonsoonScale
python -m venv .venv && source .venv/bin/activate
pip install -e ".[viz,test]"          # or: pip install -r requirements.txt
```

The core package needs NumPy, pandas, xarray, netCDF4, PyYAML and PyTorch. The `viz` extra adds matplotlib, cmocean, cartopy and Pillow, which only the figures need.

## Quick start (no data needed)

The full pipeline runs end to end on a small **synthetic** archive with the same file layout as the real data, on a CPU in about a minute:

```bash
python scripts/reproduce_results.py --synthetic
pytest                                 # 30 tests, also on synthetic data
```

The synthetic numbers are random fields, not rainfall. They only show that the code runs. For a commented walk-through of the package API, see [`examples/quickstart_synthetic.py`](examples/quickstart_synthetic.py).

## Reproducing the results

With the data archive described in [`data/README.md`](data/README.md):

```bash
export MONSOONSCALE_DATA_ROOT=/path/to/downscaling_project_data

python scripts/preprocess.py  --config configs/default.yaml     # ~1 min: raw NetCDF -> prepared arrays
python scripts/train.py       --config configs/training.yaml    # ~10 min on one GPU (30 epochs)
python scripts/evaluate.py    --config configs/evaluation.yaml  # ~5 min on CPU: predictions + all tables
python scripts/make_figures.py --config configs/evaluation.yaml # Figures 1-8 (PNG in figures/, PDF in figures/full_resolution/)
python scripts/reproduce_results.py --figures                   # all of the above, with checks
```

`reproduce_results.py` compares the benchmark with the table produced by the original research notebooks and fails if any value differs by more than 0.01 + 10⁻⁴ × |value|. Evaluating the trained checkpoints on a CPU reproduces that table to within 0.021 mm on seasonal totals of about 870 mm. The new preprocessing reproduces the original model inputs **bit for bit**. See [`docs/reproducibility.md`](docs/reproducibility.md).

To train the precipitation-only variant, or to downscale chosen seasons:

```bash
python scripts/train.py   --config configs/training.yaml --run-name ynet_tp --in-vars tp
python scripts/predict.py --config configs/default.yaml --checkpoint ynet_lean9_best.pt \
                          --years 2000 2017 --out outputs/ynet_2000_2017.nc
```

## Results

### Benchmark on the test seasons

The metric definitions follow Chandel et al. (2025); all values are in mm day⁻¹ except where stated. `Bias_*` columns are means over land cells of the absolute per-cell bias. `Bias_R95p` thresholds each product at its *own* 95th percentile of wet days, as in the reference study.

| Product | RMSE | MAE | Bias mean | Bias SD | Bias R95p (mm) | Bias R20 (days) | Bias active | Bias break | AIMR (mm) | AIMR CoV (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Y-Net, 9 predictors** | **11.81** | **6.29** | **0.71** | 6.24 | 53.17 | 5.27 | **1.57** | **0.62** | 869.2 | 7.52 |
| Y-Net, precipitation only | 12.17 | 6.36 | 0.88 | 7.03 | 68.58 | 6.24 | 2.03 | 0.62 | 813.9 | 7.82 |
| ERA5 1° + bilinear | 13.88 | 7.15 | 1.51 | 3.97 | **48.84** | 3.73 | 3.22 | 0.81 | 896.2 | 8.82 |
| ERA5 1° + bicubic | 14.57 | 7.35 | 1.52 | **3.30** | 50.72 | **3.66** | 3.19 | 0.84 | 902.0 | 8.78 |
| *Y-Net, Chandel et al. (2025)* † | *12.41* | – | *0.83* | *7.78* | *78.27* | *6.67* | *1.30* | *1.00* | *840.6* | – |
| IMD (observed) | – | – | – | – | – | – | – | – | 859.8 | 9.24 |

† Values for the same test seasons from Chandel et al. (2025). RMSE and Bias R95p are stated in the paper's abstract; the other values were transcribed from the paper and **should be checked against it** before they are cited. The comparison is indicative only: data versions, predictors (the reference study uses its own predictor set) and training runs differ. The table does not support a claim that one model is better than the other. IMD all-India rainfall for these seasons matches the value quoted in the paper (859.8 mm against 856.4 mm; CoV 9.24 % against 9.26 %).

### Extremes, spells and variability

ETCCDI-style seasonal indices use per-cell thresholds from IMD wet days in the **training** seasons (P95 = 48 mm, P99 = 89 mm averaged over land). They are averaged over the 40 test seasons.

| Product | JJAS total (mm) | Wet-day freq. | R20mm (days) | CDD (days) | CWD (days) | Rx1day (mm) | Rx5day (mm) | R95pTOT (mm) | R99pTOT (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMD (observed) | 860 | 0.46 | 13.0 | 16.6 | 13.5 | 81.0 | 172.0 | 212.3 | 68.0 |
| Y-Net, 9 predictors | 869 | 0.77 | 8.8 | 9.5 | 61.3 | 44.0 | 121.5 | 38.0 | 5.6 |
| Y-Net, precipitation only | 814 | 0.78 | 7.2 | 10.1 | 65.7 | 39.3 | 109.2 | 25.4 | 3.0 |
| ERA5 1° + bilinear | 896 | 0.68 | 11.0 | 12.2 | 40.5 | 62.0 | 148.0 | 110.6 | 31.4 |
| ERA5 1° + bicubic | 902 | 0.64 | 11.5 | 12.8 | 30.7 | 70.0 | 158.6 | 142.9 | 49.8 |

<table>
<tr>
<td width="50%"><img src="figures/fig03_samples.png" alt="Downscaling examples for dry, moderate, heavy and extreme days"><br><sub><b>Fig. 3</b> Dry, moderate, heavy and extreme days, chosen as the P5, P50 and P95 and the maximum of observed all-India daily rainfall.</sub></td>
<td width="50%"><img src="figures/fig05_extremes.png" alt="Extreme precipitation indices"><br><sub><b>Fig. 5</b> R95pTOT, R99pTOT, Rx1day and Rx5day for IMD, Y-Net and interpolation, and nine indices relative to IMD.</sub></td>
</tr>
<tr>
<td width="50%"><img src="figures/fig04_rmse_bias.png" alt="Spatial RMSE and bias"><br><sub><b>Fig. 4</b> RMSE and bias maps, the change in RMSE against bilinear interpolation, and errors by region.</sub></td>
<td width="50%"><img src="figures/fig06_variability.png" alt="Seasonal and interannual variability"><br><sub><b>Fig. 6</b> Seasonal cycle, interannual variability, regional interannual skill and composites of wet and dry monsoons.</sub></td>
</tr>
<tr>
<td width="50%"><img src="figures/fig07_distributions.png" alt="Rainfall intensity distributions"><br><sub><b>Fig. 7</b> Intensity distribution, quantile–quantile plot, error by observed intensity and exceedance frequency.</sub></td>
<td width="50%"><img src="figures/fig08_spatial_structure.png" alt="Spatial structure diagnostics"><br><sub><b>Fig. 8</b> Radial power spectra, correlation against distance, co-occurrence of extremes and daily pattern correlation.</sub></td>
</tr>
</table>

Figure 1 ([predictor channels](figures/fig01_predictors.png)) shows every input field for one day. All figures are in [`figures/`](figures); `scripts/make_figures.py` also writes vector PDFs and 300-dpi PNGs to `figures/full_resolution/`. The code for every figure is in [`src/monsoonscale/visualization/`](src/monsoonscale/visualization).

## Repository layout

```text
MonsoonScale/
├── configs/            default.yaml (paths, predictors, splits) · training.yaml · evaluation.yaml · synthetic.yaml
├── src/monsoonscale/
│   ├── data/           readers for raw NetCDF, preprocessing (training-only fitting), synthetic archive
│   ├── models/         Y-Net (checkpoint-compatible with the original research code)
│   ├── training/       training loop, masked MSE, checkpointing and resume
│   ├── evaluation/     metrics, ETCCDI-style indices, variability, spatial structure, benchmark pipeline
│   ├── visualization/  figure style, maps, architecture diagram, Figures 1-8
│   └── utils/          logging, seeding, device selection, I/O
├── scripts/            preprocess · train · evaluate · predict · make_figures · reproduce_results
├── examples/           short scripts using the package API
├── tests/              30 tests: model equivalence, metrics, indices, leakage checks, end-to-end smoke test
├── results/            result tables (CSV/JSON) and the original notebook results for verification
├── figures/            Figures 1-8 and the overview figure (PNG)
├── docs/               methodology, results, reproducibility
└── data/README.md      how to obtain and arrange the data (data and checkpoints are not tracked)
```

## Known limitations

- **Deterministic MSE training** produces conditional-mean fields. The output drizzles too often, underestimates extremes and is too smooth (see the findings above). This model should not be used to study rainfall extremes in its current form.
- **Spatial generalisation is not tested.** Training and test seasons cover the same grid, so the results describe out-of-sample *seasons*, not *locations*. The interleaved years also share decadal climate states.
- **Single runs.** Each configuration was trained once (seed 42). Without repeated runs, differences of a few tenths of a mm day⁻¹ between models carry no uncertainty estimate.
- **Training history.** The 9-predictor run was trained for 30 epochs and then resumed from its best checkpoint, without optimizer state, for 20 more. The kept checkpoint (epoch 33) comes from the resumed phase. See [`docs/methodology.md`](docs/methodology.md#6-training-monsoonscaletraining).
- **Grid registration.** ERA5 points sit on whole degrees, while IMD cells are centred at 0.25° offsets. Upsampling by ×4 with `align_corners=False` shifts the coarse field by 0.125° (about 14 km), both in the bilinear baseline and in the network's precipitation skip input. The network can learn to correct this; the baseline cannot.
- **Mixed ERA5 sources.** The daily ERA5 fields were assembled from several public ERA5 mirrors (ARCO-ERA5, WeatherBench 2 and the NSF NCAR copy). Pressure-level winds are means of four 6-hourly values rather than 24 hourly ones.
- **Approximate regions.** The core monsoon zone and the analysis regions are latitude/longitude boxes, not the official IMD regions.
- **IMD gauge density** varies in space and time, especially before the 1960s and over the Himalaya and the northeast. The target itself is uncertain there.

## Citation

If you use this code, please cite it with [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button). Please also cite **Chandel et al. (2025)**, whose experimental design this work follows, the original Y-Net paper (Liu et al., 2020), and the data sets below.

## References

- Liu, Y., Ganguly, A. R., & Dy, J. (2020). Climate downscaling using YNet: A deep convolutional network with skip connections and fusion. *Proceedings of the 26th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, 3145–3153. https://doi.org/10.1145/3394486.3403366
- Chandel, V. S., Banerjee, B., Karmakar, S., & Ghosh, S. (2025). Deep learning based statistical downscaling for enhanced representation of Indian monsoon rainfall with subseasonal variability and extremes. *Journal of Geophysical Research: Atmospheres*, 130(19), e2025JD044167. https://doi.org/10.1029/2025JD044167
- Pai, D. S., Sridhar, L., Rajeevan, M., Sreejith, O. P., Satbhai, N. S., & Mukhopadhyay, B. (2014). Development of a new high spatial resolution (0.25° × 0.25°) long period (1901–2010) daily gridded rainfall data set over India and its comparison with existing data sets over the region. *Mausam*, 65(1), 1–18.
- Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146, 1999–2049. https://doi.org/10.1002/qj.3803
- NOAA National Centers for Environmental Information (2022). ETOPO 2022 15 Arc-Second Global Relief Model. https://doi.org/10.25921/fd45-gt74
- Rajeevan, M., Gadgil, S., & Bhate, J. (2010). Active and break spells of the Indian summer monsoon. *Journal of Earth System Science*, 119, 229–247.
- Thyng, K. M., Greene, C. A., Hetland, R. D., Zimmerle, H. M., & DiMarco, S. F. (2016). True colors of oceanography: Guidelines for effective and accurate colormap selection. *Oceanography*, 29(3), 9–13. https://doi.org/10.5670/oceanog.2016.66
- Zhang, X., et al. (2011). Indices for monitoring changes in extremes based on daily temperature and precipitation data. *WIREs Climate Change*, 2, 851–870. https://doi.org/10.1002/wcc.147

## Acknowledgements

The rainfall data are from the India Meteorological Department, Pune. The ERA5 data were produced by ECMWF for the Copernicus Climate Change Service; this work contains modified Copernicus Climate Change Service information (2026). Elevation is from NOAA NCEI's ETOPO 2022. The colour maps are from cmocean (Thyng et al., 2016) and ColorBrewer, and the line colours follow the Okabe–Ito palette.

## License

The code is released under the MIT License ([`LICENSE`](LICENSE)). The data sets are **not** redistributed here; their own terms apply (see [`data/README.md`](data/README.md)).
