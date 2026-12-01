# Forecasting Heavy Winter Rainfall in Sacramento

ECS 289G · Group 5 — Lucas Hornung, Sarvesh Halbe, Steven Trujillo, Vikhas Somasundaram Giri, Willian Klippel-Huber

> **Branch `Sarvesh`:** what changed compared to `main`, and why, is in **[README_Sarvesh.md](README_Sarvesh.md)**.
> It covers the Nov–Mar season, GHCN-Daily rain totals, late-evening features, cross-validation, the
> main-vs-v2 ablation, all models retrained and tested once against HRRR, and a 75th-percentile sensitivity check.
> It opens with the key findings for the report.

**Due:** 4-page report and recorded presentation Mon Nov 30. Live presentations Dec 1 and 3.

## Goal

Predict heavy winter rain in Sacramento for the next 24 hours using only low-cost local
weather-station data, and test whether a lightweight ML model beats persistence ("the next
24 hours will look like the last 24 hours").

| | |
|---|---|
| **Input** | Previous 1–5 days of station readings: pressure, dew point, wind direction, rainfall (Sacramento + nearby upwind stations) |
| **Output** | (1) Heavy-rain event in the next 24 h: yes/no. (2) 24-hour rainfall total in mm |
| **Data** | Hourly NOAA observations (ISD/LCD, e.g. via `meteostat`), Dec–Feb, as many winters as records allow |
| **Heavy rain** | 90th percentile of wet-day totals in the training period |
| **Split** | Whole winters, chronological: 70% train / 15% validation / 15% test |
| **Baselines** | Persistence (required), climatology, logistic regression; HRRR as optional professional reference |
| **Metrics** | CSI (main), precision, hit rate, MAE; paired block-bootstrap 90% CI for the CSI difference |

## Pipeline

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/dataset_downloader.py  # raw hourly station data -> data/raw_data/ (gitignored)
.venv/bin/python scripts/ghcnd_downloader.py    # official daily rain totals -> data/ghcnd_daily.csv (see README_Sarvesh.md)
.venv/bin/python scripts/data_report.py         # coverage + heavy-rain risk check
.venv/bin/python scripts/data_preprocess.py     # clean daily table + train/val/test split
.venv/bin/python scripts/hrrr_downloader.py     # HRRR forecasts (already in data/hrrr_daily.csv)
.venv/bin/python train.py                       # fit models -> weights/<tag>/, results/<tag>/train.json
.venv/bin/python train.py --grid                # grid search on val -> weights/<tag>_tuned/
.venv/bin/python evaluate.py --split val        # scores -> results/<tag>/metrics_<split>.json
.venv/bin/python evaluate.py --split test       # final scores on the test winters
.venv/bin/python leaderboard.py                 # all configs, times, scores -> results/leaderboard.csv
```

## Stations

| ICAO | Station | Use |
|------|---------|-----|
| KSAC | Sacramento Executive Airport (target) | Required: a day is kept only if KSAC and KSFO are both complete |
| KSFO | San Francisco International Airport | Required |
| KSCK | Stockton Metropolitan Airport | Optional: in the data (blank on incomplete days), used only by `*_all_stations` models |
| KSMX | Santa Maria Public Airport | Optional, same as KSCK |
| KSJC | San Jose International Airport | Optional, same as KSCK |
| KSMF | Sacramento International Airport | Downloaded, unused: almost no hourly rain before 2004 |
| KOAK | Oakland International Airport | Downloaded, unused: same as KSMF |
| KEKA | Eureka, Woodley Island | Downloaded, unused: record starts 2005 and has no complete days |

The ML models use KSAC + KSFO by default; the `*_all_stations` variants add KSCK, KSMX and KSJC
and so far score lower on test. Each model's stations are in `weights/<tag>/config.json` and the
leaderboard's `stations` column.
