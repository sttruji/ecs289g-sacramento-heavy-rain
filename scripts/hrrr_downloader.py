"""Download HRRR 06 UTC 24-hour rain forecasts at KSAC for each Nov-Mar day (2018 on) to data/hrrr_daily.csv."""

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from herbie import Herbie

from dataset_downloader import last_complete_winter

KSAC = (38.507, -121.496)  # NOAA ISD station history
FIRST_WINTER = 2018
RUN_HOUR = 6
START_FXX, END_FXX = 2, 26  # 08 UTC on D to 08 UTC on D+1
WORKERS = 8
ATTEMPTS = 3

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "hrrr_daily.csv"


def apcp_at_ksac(run: pd.Timestamp, fxx: int) -> float:
    """Precipitation (mm) accumulated from the start of the run to forecast hour fxx."""
    H = Herbie(run, model="hrrr", product="sfc", fxx=fxx, save_dir=tempfile.gettempdir(), verbose=False)
    ds = H.xarray(f":APCP:surface:0-{fxx} hour acc")
    lon = (ds.longitude.values + 180) % 360 - 180
    iy, ix = np.unravel_index(((ds.latitude.values - KSAC[0]) ** 2 + (lon - KSAC[1]) ** 2).argmin(), lon.shape)
    return float(ds["tp"].values[iy, ix])


def forecast_day(day: pd.Timestamp) -> float:
    run = day + pd.Timedelta(hours=RUN_HOUR)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return round(apcp_at_ksac(run, END_FXX) - apcp_at_ksac(run, START_FXX), 1)
        except Exception as error:  # network hiccup, or run/field missing from the archive
            if attempt == ATTEMPTS:
                print(f"  {day.date()}: no forecast ({error})", flush=True)
    return np.nan


def winter_days(winter: int) -> pd.DatetimeIndex:
    return pd.date_range(f"{winter}-11-01", f"{winter + 1}-04-01", inclusive="left", name="date")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start-year", type=int, default=FIRST_WINTER, help="first winter (December year)")
    parser.add_argument("--end-year", type=int, default=last_complete_winter(date.today()), help="last winter (December year)")
    args = parser.parse_args()

    known = pd.Series(dtype=float)
    if OUT_PATH.exists():
        known = pd.read_csv(OUT_PATH, parse_dates=["date"], index_col="date")["hrrr_prcp"].dropna()

    frames = [known.to_frame().assign(winter=known.index.year - (known.index.month < 11))] if len(known) else []
    with ProcessPoolExecutor(WORKERS) as pool:
        for winter in range(args.start_year, args.end_year + 1):
            days = winter_days(winter).difference(known.index)
            prcp = list(pool.map(forecast_day, days))
            frames.append(pd.DataFrame({"winter": winter, "hrrr_prcp": prcp}, index=days.rename("date")))
            print(f"winter {winter}: {np.isfinite(prcp).sum()}/{len(days)} new days", flush=True)

    out = pd.concat(frames)[["winter", "hrrr_prcp"]].sort_index()
    out = out[~out.index.duplicated(keep="first")]
    out.to_csv(OUT_PATH)
    print(f"{out['hrrr_prcp'].notna().sum():,}/{len(out):,} days -> {OUT_PATH.relative_to(OUT_PATH.parent.parent)}")


if __name__ == "__main__":
    main()
