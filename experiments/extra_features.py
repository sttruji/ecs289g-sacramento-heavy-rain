"""Extra daily features from the last 6 hours of each PST day (pressure, wind, rain, moisture flow) per station."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.data_preprocess import DAY_SHIFT, load_hourly  # noqa: E402

STATIONS = ["KSAC", "KSFO", "KSCK", "KSMX", "KSJC"]
EOD_HOURS = 6
EOD_MIN_HOURS = 4
OUT = ROOT / "data" / "extra_features.csv"


def specific_humidity(dwpt: pd.Series, pres: pd.Series) -> pd.Series:
    """Specific humidity (g/kg) from dew point (degC) and pressure (hPa), Bolton (1980) vapour pressure."""
    e = 6.112 * np.exp(17.67 * dwpt / (dwpt + 243.5))
    return 1000 * 0.622 * e / (pres - 0.378 * e)


def station_features(icao: str) -> pd.DataFrame:
    df = load_hourly(icao)
    local = df.index - DAY_SHIFT
    df["date"], df["hour"] = local.normalize(), local.hour  # hour 23 = reading ending at midnight
    eod = df[df["hour"] >= 24 - EOD_HOURS].copy()
    eod["q"] = specific_humidity(eod["dwpt"], eod["pres"])
    sw = (eod["wind_u"] + eod["wind_v"]) / np.sqrt(2)  # component toward the north-east
    eod["moist_flow"] = eod["q"] * sw

    g = eod.groupby("date")
    pres = eod.dropna(subset=["pres"]).groupby("date")["pres"]
    out = pd.DataFrame({
        "eod_pres_change": pres.last() - pres.first(),
        "eod_wind_u": g["wind_u"].mean(),
        "eod_wind_v": g["wind_v"].mean(),
        "eod_prcp": g["prcp"].sum(min_count=1),
        "eod_dwpt": g["dwpt"].mean(),
        "eod_q": g["q"].mean(),
        "eod_moist_flow": g["moist_flow"].mean(),
    })
    # Blank a value when too few of the six readings exist
    counts = g[["pres", "wind_u", "wind_v", "prcp", "dwpt", "q", "moist_flow"]].count()
    counts.columns = out.columns
    out = out.where(counts >= EOD_MIN_HOURS)
    # Pressure change also needs readings near both ends of the window
    first_h = eod.dropna(subset=["pres"]).groupby("date")["hour"].min()
    last_h = eod.dropna(subset=["pres"]).groupby("date")["hour"].max()
    out["eod_pres_change"] = out["eod_pres_change"].where((first_h <= 24 - EOD_HOURS + 1) & (last_h >= 22))
    return out.round(3).add_prefix(f"{icao}_")


def main() -> None:
    df = pd.concat([station_features(icao) for icao in STATIONS], axis=1)
    df.index.name = "date"
    df.to_csv(OUT)
    print(f"{len(df):,} days -> {OUT.relative_to(ROOT)}")
    print(df.notna().mean().round(2).to_string())


if __name__ == "__main__":
    main()
