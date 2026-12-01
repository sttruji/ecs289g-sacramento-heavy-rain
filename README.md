# Forecasting Heavy Winter Rainfall in Sacramento

ECS 289G · Group 5 — Lucas Hornung, Sarvesh Halbe, Steven Trujillo, Vikhas Somasundaram Giri, Willian Klippel-Huber

Predict heavy winter rain in Sacramento (KSAC) for the next 24 hours using only low-cost weather-station
observations, test whether lightweight ML models beat persistence ("the next 24 hours will look like the
last 24 hours"), and compare them with NOAA's operational HRRR forecast model.

`main` holds the shared baseline pipeline. Extended work is on the branches listed under [Branches](#branches).

## Report results

The report's results come from the v2 pipeline on the `Sarvesh` branch
([V2 README](https://github.com/sttruji/ecs289g-sacramento-heavy-rain/blob/Sarvesh/README_V2.md)), with figures
from `willian/meteorology-analysis`. Test winters 2019–25, 20 heavy-rain days (≥ 23.4 mm):

| Model | Test CSI | Test AP |
|---|---|---|
| Logistic regression | 0.222 | 0.329 |
| XGBoost | 0.200 | 0.380 |
| GRU | 0.273 | 0.425 |
| HRRR | 0.324 | 0.539 |
| Persistence | 0.000 | — |

Every station-only model beats persistence, and the late-evening features give most of the gain. HRRR leads for
the heaviest storms; at ≥ 14.2 mm the best station model comes close (CSI 0.37 vs 0.40).

## Run it

**Score the trained models without training.** The data and trained models are in the repo, except five
models that come out slightly differently on each machine (XGBoost and the untuned random forests). Train
those five, then score everything:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python train.py --models xgboost xgboost_all_stations random_forest random_forest_all_stations
.venv/bin/python train.py --grid --models xgboost   # xgboost_tuned
.venv/bin/python evaluate.py --split test           # scores every model in weights/
```

Retrained XGBoost and random forest scores can differ slightly from the tables in this README; all other models match.

[QUICKSTART.md](QUICKSTART.md) has the minimal commands from data download to test scores. The full pipeline
(retrains every model, overwriting the included ones):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/dataset_downloader.py  # raw hourly station data -> data/raw_data/ (gitignored)
.venv/bin/python scripts/data_report.py         # coverage + heavy-rain risk check
.venv/bin/python scripts/data_preprocess.py     # clean daily table + train/val/test split
.venv/bin/python scripts/hrrr_downloader.py     # HRRR forecasts (already in data/hrrr_daily.csv)
.venv/bin/python train.py                       # fit models -> weights/<tag>/, results/<tag>/train.json
.venv/bin/python train.py --grid                # grid search on val -> weights/<tag>_tuned/
.venv/bin/python evaluate.py --split val        # scores -> results/<tag>/metrics_<split>.json
.venv/bin/python evaluate.py --split test       # final scores on the test winters
.venv/bin/python leaderboard.py                 # all configs, times, scores -> results/leaderboard.csv
```

Optional: `scripts/ghcnd_downloader.py` downloads NOAA's official daily rain totals (GHCN-Daily) to
`data/ghcnd_daily.csv`, to check the hourly rain sums against.

## What `main` contains

| | |
|---|---|
| **Input** | Previous 1–5 days of daily values at KSAC and KSFO: rain, pressure (mean, change, range), dew point, temperature (mean, range), wind speed and wind u/v |
| **Output** | (1) Heavy-rain day at KSAC: yes/no. (2) 24-hour rain total in mm |
| **Data** | Hourly NOAA observations via Meteostat, Dec–Feb, Pacific Standard Time midnight-to-midnight days. A day needs at least 20 of 24 hourly readings for each variable. 4,076 days over 48 winters, 1973–2025 (1993–97 dropped for incomplete hourly records) |
| **Heavy rain** | At least 22.3 mm: the 90th percentile of training wet-day (≥ 1 mm) totals |
| **Split** | Whole winters, chronological: train 1973–2011 (72 heavy days), val 2012–18 (22), test 2019–25 (12) |
| **Models** | Persistence, climatology, logistic regression, random forest, XGBoost, GRU, graph attention network (GAT) and supervised VAE (`models/`). `_tuned` versions are grid-searched on val. HRRR is the professional reference |
| **Metrics** | CSI (main), precision, hit rate, MAE; paired winter-block bootstrap 90% CI for the CSI difference against persistence |
| **Experiments** | `experiments/`: random forest with evening (last 6 h) inputs and moisture flow, plus attribution (shuffle and remove tests, SHAP). See [experiments/README.md](experiments/README.md) |

`results/leaderboard.csv` has every model's settings, stations, timings and scores, one row per model in
alphabetical order (not ranked). Selected test results for this baseline (not the report's):

| Model | Test CSI | Test MAE (mm) |
|---|---|---|
| Persistence | 0.000 | 3.16 |
| Climatology (tuned) | 0.029 | 3.71 |
| Logistic regression (tuned) | 0.229 | n/a |
| Random forest (tuned) | 0.196 | 2.65 |
| XGBoost (tuned) | 0.133 | 2.56 |
| GRU (tuned) | 0.184 | 2.12 |
| GAT (tuned) | 0.161 | 2.21 |
| Supervised VAE, `vae_today` (tuned) | 0.186 | 2.20 |
| HRRR | 0.333 | 1.57 |

The test winters hold only 12 heavy days, so one hit moves CSI by about 0.03.

## Branches

| Branch | Builds on | What it adds | Start with |
|---|---|---|---|
| [`Sarvesh`](https://github.com/sttruji/ecs289g-sacramento-heavy-rain/tree/Sarvesh) | `main` | **Data pipeline v2:** Nov–Mar season, official GHCN-Daily rain totals and late-evening features, plus cross-validated evaluation. The evening features give most of the gain, the top models tie, and at ≥ 14.2 mm the best station model comes close to HRRR | [V2 README](https://github.com/sttruji/ecs289g-sacramento-heavy-rain/blob/Sarvesh/README_V2.md) |
| [`willian/meteorology-analysis`](https://github.com/sttruji/ecs289g-sacramento-heavy-rain/tree/willian/meteorology-analysis) | `Sarvesh` | Everything on `Sarvesh`, plus meteorology analysis (per-day test predictions, model feature weights, GAT attention, VAE latent space, the 20 test storms) and the report figures (station map, model benchmark, ablation and sensitivity, storm case studies) | `scripts/meteorology_analysis.py`, `scripts/generate_report_figures.py` |

- Switch with `git switch <branch>`, then install that branch's `requirements.txt`.
- The figure scripts on `willian/meteorology-analysis` also need `pip install matplotlib pillow pyshp`.
- Scores on `Sarvesh` and `willian/meteorology-analysis` are not comparable with `main`'s. They use
  different days, labels and threshold (23.4 mm instead of 22.3 mm).

## Stations

| ICAO | Station | Use |
|------|---------|-----|
| KSAC | Sacramento Executive Airport (target) | Required: a day is kept only if KSAC and KSFO are both complete |
| KSFO | San Francisco International Airport | Required |
| KSCK | Stockton Metropolitan Airport | Optional: in the data (blank on incomplete days), used only by `*_all_stations` models and the GAT |
| KSMX | Santa Maria Public Airport | Optional, same as KSCK |
| KSJC | San Jose International Airport | Optional, same as KSCK |
| KSMF | Sacramento International Airport | Downloaded, unused: almost no hourly rain before 2004 |
| KOAK | Oakland International Airport | Downloaded, unused: same as KSMF |
| KEKA | Eureka, Woodley Island | Downloaded, unused: record starts 2005 and has no complete days |

The `*_all_stations` variants add KSCK, KSMX and KSJC and score lower on test than the KSAC + KSFO defaults.

`data/weather_data.nc` is a separate daily dataset (raw NOAA ISD, 6 stations, Jan 1973–Feb 2025) kept for
reference. No script reads it, and its rain is recorded as 0 instead of missing before winters 1996–1998.
