# Data pipeline v2

Branch `Sarvesh` · Sarvesh Halbe

A better dataset and a fairer evaluation for the heavy-rain models.

## What changed

| | `main` | v2 |
|---|---|---|
| Season | Dec–Feb | Nov–Mar |
| Rain totals | Summed hourly reports | NOAA GHCN-Daily official totals |
| Features | Daily values | Daily values + the last 6 hours of each evening |
| Winters / days | 48 / 4,076 | 53 / 7,993 |
| Heavy-rain days (train / val / test) | 72 / 22 / 12 | 144 / 31 / 20 |

- **Nov–Mar** adds storms from November and March.
- **GHCN-Daily** fills gaps in the hourly record, including the missing 1993–97 winters.
- **Late-evening features** (6 pm–midnight) catch storms the evening before they arrive.

## How it's evaluated

- `crossval.py`: each of the 46 training winters is held out in turn, so models are compared on 175 heavy days
  instead of 31. The test winters are never used here.
- `crossval_ablation.py`: adds the v2 changes one at a time to see which one helps.
- `train.py --cv`: trains the cross-validation picks on all 46 winters, then scores the test winters once.
- `sensitivity.py`: repeats everything at a lower threshold (≥ 14.2 mm).

## Results

| Model | CV AP | Test CSI | Test AP |
|---|---|---|---|
| Logistic regression | 0.220 | 0.222 | 0.329 |
| XGBoost | 0.231 | 0.200 | 0.380 |
| GRU | 0.229 | 0.273 | 0.425 |
| HRRR | — | 0.324 | 0.539 |
| Persistence | — | 0.000 | — |

- Every station-only model beats persistence.
- The late-evening features give most of the ~40% AP gain over `main`.
- The three models are tied in cross-validation.
- At ≥ 14.2 mm, XGBoost catches 33 of 46 storms to HRRR's 32 (CSI 0.37 vs 0.40), a difference that is not
  statistically significant.

## Run it

The processed data is already in `data/`. To rebuild it:

```bash
python scripts/dataset_downloader.py && python scripts/ghcnd_downloader.py && python scripts/data_preprocess.py
```

Then:

```bash
python crossval.py --grid        # pick settings by cross-validation
python train.py --cv             # train the picks on all 46 winters
python evaluate.py --split test
python sensitivity.py            # 75th-percentile check
```

On macOS, XGBoost needs `brew install libomp`.
