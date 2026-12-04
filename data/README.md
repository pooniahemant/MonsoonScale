# Data

No data are tracked in this repository. Point the code at a data tree with:

```bash
export MONSOONSCALE_DATA_ROOT=/path/to/data     # or: --data-root /path/to/data on any script
```

## Expected layout

```text
$MONSOONSCALE_DATA_ROOT/
├── era5/daily_1deg/<var>/era5_<var>_daily_<YYYY>.nc   # 31 May–1 Oct (124 days), lat 39..6 °N × lon 66..101 °E (34 × 36)
├── imd/rain_jjas_0p25/imd_rain_jjas_<YYYY>.nc         # 1 Jun–30 Sep (122 days), lat 5.5..39.25 °N × lon 65.5..101.25 °E (136 × 144)
├── static/elevation_0p25.nc                           # variable "elev" (m) on the IMD grid
├── prepared/                                          # written by scripts/preprocess.py
└── checkpoints/                                       # written by scripts/train.py
```

`<var>` is one of `tp t2m msl u10 v10 u850 v850 u500 v500`. Seasons 1940–2025 are used (86 files per variable). Each ERA5 file holds one variable in a `(time, lat, lon)` array. Each IMD file holds the variable `rain` in mm day⁻¹, with ocean and padding cells set to 0. File-name patterns can be changed in `configs/default.yaml`.

Total size: about 0.4 GB of ERA5 daily 1° files, 0.14 GB of IMD files, and 1.2 GB of prepared arrays.

## Variables

| Variable | Description | Units | Daily value | Upstream source used for this archive |
|---|---|---|---|---|
| IMD `rain` | Gridded daily rainfall (Pai et al., 2014) | mm day⁻¹ | gauge day ending around 08:30 IST | IMD Pune, 0.25° binary files, 1901–2025 |
| `tp` | ERA5 total precipitation | mm day⁻¹ | sum of hourly totals, 00–23 UTC | ARCO-ERA5 (Google Cloud) daily totals; hourly ARCO for 1940–59 and 2025 |
| `t2m` | ERA5 2 m temperature | °C | mean of 24 hourly values | NSF NCAR ERA5 copy on AWS, plus a local copy |
| `msl` | ERA5 mean sea-level pressure | Pa | mean of 24 hourly values | NSF NCAR ERA5 copy on AWS |
| `u10`, `v10` | ERA5 10 m wind | m s⁻¹ | mean of 24 hourly values | NSF NCAR ERA5 copy on AWS, plus a local copy |
| `u850`, `v850`, `u500`, `v500` | ERA5 pressure-level wind | m s⁻¹ | mean of 00/06/12/18 UTC | WeatherBench 2 ERA5 (1959–2022) and ARCO-ERA5 (other years) |
| `elev` | Surface elevation, 0.25° cell mean | m | – | ETOPO 2022 60″ surface (NOAA NCEI) |

The 1° fields are ERA5 values at whole-degree points of the native 0.25° grid. They are subsampled, not area-averaged.

## How to obtain the data

1. **IMD rainfall.** Download the 0.25° daily gridded rainfall from IMD Pune's data portal (https://www.imdpune.gov.in, "Gridded Data"). Convert each year to NetCDF on the 136 × 144 grid above, keeping 1 June–30 September and padding with zeros. Read IMD's terms of use before sharing derived data.
2. **ERA5.** Retrieve hourly single-level fields and 6-hourly (or hourly) pressure-level winds from the Copernicus Climate Data Store (https://cds.climate.copernicus.eu) or a public mirror (ARCO-ERA5, WeatherBench 2, NSF NCAR on AWS). Extract the India box and aggregate to daily values as in the table above. Then keep the whole-degree points, 31 May–1 October.
3. **Elevation.** Download `ETOPO_2022_v1_60s_N90W180_surface.nc` from NOAA NCEI (doi:10.25921/fd45-gt74). Average it to the IMD cells with cos(lat) weighting, after setting ocean pixels to 0.

The scripts used to build the original archive depend on the local storage layout and are not included here. The processing conventions above are what they implement.

## Licences and redistribution

- **ERA5:** Copernicus licence. Free use with attribution ("Contains modified Copernicus Climate Change Service information").
- **IMD gridded rainfall:** provided by the India Meteorological Department for research use. Do not redistribute the raw or prepared arrays without checking IMD's current terms. This repository contains only derived statistics and figures.
- **ETOPO 2022:** NOAA product, public domain in the United States; cite the DOI.

## Synthetic stand-in

`monsoonscale.data.synthetic.make_synthetic_archive` writes a small archive with the same layout for tests and demonstrations:

```bash
python scripts/reproduce_results.py --synthetic    # writes outputs/synthetic/data
```

Synthetic data are random fields. They are not rainfall, and nothing scientific is derived from them.
