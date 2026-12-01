# Forecasting Heavy Winter Rainfall in Sacramento

ECS 289G · Group 5 — Lucas Hornung, Sarvesh Halbe, Steven Trujillo, Vikhas Somasundaram Giri, Willian Klippel-Huber

Predict heavy winter rain in Sacramento (KSAC) for the next 24 hours using only low-cost weather-station
observations, test whether lightweight ML models beat persistence ("the next 24 hours will look like the
last 24 hours"), and compare them with NOAA's operational HRRR forecast model.

> **Branch `Sarvesh`:** data pipeline v2 and the report's results. See [README_V2.md](README_V2.md).
> `main` holds the shared baseline; other branches are listed under [Branches](#branches).

## Report results

The report's results come from this branch, with figures from `willian/meteorology-analysis`. Test winters
2019–25, 20 heavy-rain days (≥ 23.4 mm):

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

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py --cv
python train.py --models persistence climatology hrrr
python evaluate.py --split test --models persistence climatology hrrr logistic_regression_cv xgboost_cv gru_cv
```

This reproduces the table above in about 10 seconds; the data and chosen settings are already in the repo. Slower
steps (75th-percentile check, cross-validation tuning, rebuilding the data) are in [README_V2.md](README_V2.md).
On macOS, XGBoost needs `brew install libomp`.

## Branches

| Branch | Builds on | What it adds | Start with |
|---|---|---|---|
| [`Sarvesh`](https://github.com/sttruji/ecs289g-sacramento-heavy-rain/tree/Sarvesh) | `main` | **Data pipeline v2:** Nov–Mar season, official GHCN-Daily rain totals and late-evening features, plus cross-validated evaluation. The evening features give most of the gain, the top models tie, and at ≥ 14.2 mm the best station model comes close to HRRR | [V2 README](README_V2.md) |
| [`willian/meteorology-analysis`](https://github.com/sttruji/ecs289g-sacramento-heavy-rain/tree/willian/meteorology-analysis) | `Sarvesh` | Everything on `Sarvesh`, plus meteorology analysis (per-day test predictions, model feature weights, GAT attention, VAE latent space, the 20 test storms) and the report figures (station map, model benchmark, ablation and sensitivity, storm case studies) | `scripts/meteorology_analysis.py`, `scripts/generate_report_figures.py` |

- Switch with `git switch <branch>`, then install that branch's `requirements.txt`.
- The figure scripts on `willian/meteorology-analysis` also need `pip install matplotlib pillow pyshp`.
- Scores on `main` are not comparable with this branch's. They use different days, labels and threshold
  (22.3 mm instead of 23.4 mm).

## Stations

| ICAO | Station | Use |
|------|---------|-----|
| KSAC | Sacramento Executive Airport (target) | Required: a day is kept only if its KSAC rain total is known |
| KSFO | San Francisco International Airport | Required: a day is kept only if KSFO is complete |
| KSCK | Stockton Metropolitan Airport | Optional: in the data (blank when incomplete), used only by `*_all_stations` models and the GAT |
| KSMX | Santa Maria Public Airport | Optional, same as KSCK |
| KSJC | San Jose International Airport | Optional, same as KSCK |
| KSMF | Sacramento International Airport | Downloaded, unused: almost no hourly rain before 2004 |
| KOAK | Oakland International Airport | Downloaded, unused: same as KSMF |
| KEKA | Eureka, Woodley Island | Downloaded, unused: record starts 2005 and has no complete days |

`data/weather_data.nc` is a separate daily dataset (raw NOAA ISD, 6 stations, Jan 1973–Feb 2025) kept for
reference. No script reads it.
