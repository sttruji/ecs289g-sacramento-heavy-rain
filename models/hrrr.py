"""HRRR reference: NOAA's 3 km forecast read from data/hrrr_daily.csv, thresholded for heavy rain (NaN before 2018)."""

import json
from pathlib import Path

import pandas as pd

from scripts.data_preprocess import heavy_threshold

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights"
FORECASTS = ROOT / "data" / "hrrr_daily.csv"


class HRRR:
    name = "hrrr"
    trainable = False

    def fit(self, df: pd.DataFrame) -> "HRRR":
        """Nothing to learn except the heavy-rain threshold (mm) from the training winters."""
        self.cutoff = float(heavy_threshold(df))
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """24-hour rain total (mm) for each day."""
        forecasts = pd.read_csv(FORECASTS, parse_dates=["date"], index_col="date")["hrrr_prcp"]
        return forecasts.reindex(df.index)

    def predict_heavy(self, df: pd.DataFrame) -> pd.Series:
        """Heavy-rain event (1/0) for each day."""
        rain = self.predict(df)
        return (rain >= self.cutoff).astype("Int64").mask(rain.isna())

    def save(self, directory: Path | None = None) -> Path:
        directory = Path(directory or WEIGHTS_DIR / self.name)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model.json").write_text(json.dumps(vars(self), indent=2))
        return directory

    @classmethod
    def load(cls, directory: Path | None = None) -> "HRRR":
        directory = Path(directory or WEIGHTS_DIR / cls.name)
        model = cls()
        model.__dict__.update(json.loads((directory / "model.json").read_text()))
        return model
