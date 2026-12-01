# Quickstart

The minimum to download the data, preprocess it, train models and score them on the test winters.
See [README.md](README.md) for the full pipeline and the branches with extended work.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Data: hourly station observations
.venv/bin/python scripts/dataset_downloader.py   # -> data/raw_data/

# Preprocess: clean daily table and train/val/test split
.venv/bin/python scripts/data_preprocess.py      # -> data/clean_daily.csv, data/train_data/, data/test_data/

# Train and evaluate (any tags from MODELS in train.py; use the same list in both)
.venv/bin/python train.py --models persistence logistic_regression xgboost gru hrrr
.venv/bin/python evaluate.py --split test --models persistence logistic_regression xgboost gru hrrr
```

Trained models go to `weights/<model>/` and test scores to `results/<model>/metrics_test.json`.
HRRR forecasts are already in `data/hrrr_daily.csv`, so they need no download.
Pass `--models` to `evaluate.py`: without it, it scores every model in `weights/`, and XGBoost and
the untuned random forests are not included in the repo, so they need training first (see README.md).
