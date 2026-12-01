# Data pipeline v2 and cross-validated evaluation

Branch `Sarvesh` · Sarvesh Halbe

Three changes to the daily table, then a re-evaluation of the models with leave-one-winter-out cross-validation
(CV), CV tuning, one final test, and a 75th-percentile sensitivity check.

## Summary

| | `main` | This branch |
|---|---|---|
| Season | Dec–Feb | Nov–Mar |
| Target rain | Sum of hourly ISD reports | NOAA GHCN-Daily official totals (hourly sum as fallback) |
| Features | Daily values | Daily values + last 6 hours of each day (18:00–24:00 PST) |
| Winters / days | 48 / 4,076 | 53 / 7,993 |
| Heavy-rain threshold | 22.3 mm | 23.4 mm |
| Heavy days train / val / test | 72 / 22 / 12 | 144 / 31 / 20 |

Val (2012–18) and test (2019–25) winters are the same as `main`, but days, labels and threshold differ, so scores
are not comparable with `main`'s leaderboard.

## Data changes

**1. Nov–Mar season.** Dec–Feb gave about 2.2 heavy days per winter, too few to separate models. November and
March are real storm months; heavy days by month are Nov 22, Dec 46, Jan 49, Feb 53, Mar 25. Mean KSAC rain
(GHCN-Daily, winters 1973–2025): Nov 48, Dec 81, Jan 87, Feb 83, Mar 69, Apr 31 mm.

**2. GHCN-Daily rain totals** (`scripts/ghcnd_downloader.py`). The hourly record has no KSAC rain in 1994–97 and
drops hours on storm days, so hourly sums undercount: 24 heavy days fall below the threshold and 39 more are
missing entirely (e.g. 2025-11-13: 0.7 mm hourly vs 36.3 mm official). GHCN-Daily uses the same
midnight-to-midnight PST day. Winters 1993–97 are recovered (27 heavy days). A missing hourly variable now blanks
only that variable instead of dropping the day.

**3. Late-evening features.** Six columns per station from 18:00–24:00 PST: `pres_late`, `pres_late_change`
(21–24h minus 15–18h), `dwpt_late`, `wind_u_late`, `wind_v_late`, `prcp_late`. 29% of heavy days follow a dry
(< 1 mm) day, so the warning is in the evening before. Each correlates more strongly with next-day heavy rain
than its daily version (e.g. KSFO southerly wind 0.20 → 0.24). Features are lagged, so there is no leakage.

## Cross-validation (`crossval.py`)

Each of the 46 train+val winters is held out in turn (175 heavy days); the test winters are never used. Main
metric: average precision (AP; random ≈ 0.025). 90% CIs resample whole winters. Neural models early-stop on the
last 5 training winters of each fold and are averaged over seeds.

## Ablation (`crossval_ablation.py`)

Each data version trains on its own table, then all are scored on the same 3,527 Dec–Feb days against GHCN-Daily
truth. AP, with the change vs A:

| Version | Logistic regression | XGBoost | GRU |
|---|---|---|---|
| A `main` | 0.149 | 0.153 | 0.123 |
| B + Nov–Mar | 0.142 | 0.132 | 0.148 |
| C + GHCN-Daily | 0.155 | 0.161 | 0.158 |
| D + late evening | **0.210** (+0.061 [+0.026, +0.101]) | **0.214** (+0.061 [+0.010, +0.123]) | **0.192** (+0.069 [+0.038, +0.106]) |

v2 beats `main` for every model. Most of the gain comes from the late-evening features; for the GRU, B and C
also help.

## Final models (`crossval.py --grid`, `train.py --cv`)

Settings and cutoffs are chosen by CV AP, then refit on train+val as `<model>_cv` and scored once on test.

| Model | Settings | CV AP [90% CI] | Test CSI | Test AP |
|---|---|---|---|---|
| Logistic regression | C = 10, 1 day | 0.220 [0.176, 0.276] | 0.222 | 0.329 |
| XGBoost | depth 5, lr 0.03, 100 trees, 1 day | 0.231 [0.176, 0.292] | 0.200 | 0.380 |
| GRU (3 seeds) | 32 hidden, 1 day, 8 epochs | 0.229 [0.180, 0.281] | 0.273 | 0.425 |
| HRRR | | | 0.324 | 0.539 |
| Persistence | | | 0.000 | |

Every model beats persistence (all CIs above zero). The three are tied in CV and all choose 1 day of history.
HRRR still leads at this threshold. Test has only 20 events, so models should not be ranked by test scores.

## 75th-percentile check (`sensitivity.py`)

Heavy rain at ≥ 14.2 mm (453 events, 46 in test), same data, splits and CV-selected settings.

| Model | Test CSI | Hits / misses / false alarms | CSI − HRRR [90% CI] |
|---|---|---|---|
| Logistic regression | 0.315 | 29 / 17 / 46 | −0.080 [−0.197, −0.004] |
| XGBoost | 0.371 | 33 / 13 / 43 | −0.024 [−0.093, +0.048] |
| GRU | 0.342 | 26 / 20 / 30 | −0.053 [−0.124, −0.006] |
| HRRR | 0.395 | 32 / 14 / 35 | |

The ablation and CV ties hold. The best station model is statistically indistinguishable from HRRR here, so
HRRR's advantage is mainly in the most extreme storms.

## Reproduce

```bash
python scripts/dataset_downloader.py
python scripts/ghcnd_downloader.py
python scripts/hrrr_downloader.py
python scripts/data_preprocess.py
python crossval.py
python crossval_ablation.py --models logistic_regression xgboost gru --seeds 3
python crossval.py --grid
python train.py && python train.py --grid && python train.py --cv
python evaluate.py --split val && python evaluate.py --split test
python leaderboard.py
python sensitivity.py --percentile 75 --seeds 3
```

On macOS, XGBoost needs OpenMP (`brew install libomp`); `models/__init__.py` imports XGBoost before PyTorch to
avoid a crash.
