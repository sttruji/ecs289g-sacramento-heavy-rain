"""
Download official daily rain totals (NOAA GHCN-Daily, midnight-to-midnight local standard time).

Hourly ISD sums miss heavy days (e.g. KSAC 1994-97), so data_preprocess.py uses these as
{ICAO}_prcp and the target, falling back to hourly sums. QC-flagged values are dropped.
Writes data/ghcnd_daily.csv (mm, one column per station, Oct-Apr).

Usage:
    python scripts/ghcnd_downloader.py
"""

from pathlib import Path

import pandas as pd

STATIONS = {
    "KSAC": "USW00023232",  # Sacramento Executive Airport (target)
    "KSFO": "USW00023234",  # San Francisco International Airport
    "KSCK": "USW00023237",  # Stockton Metropolitan Airport
    "KSJC": "USW00023293",  # San Jose International Airport
    "KSMX": "USW00023273",  # Santa Maria Public Airport
}

URL = "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/{id}.csv"
FIRST_YEAR = 1973
MONTHS = [10, 11, 12, 1, 2, 3, 4]

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "ghcnd_daily.csv"


def daily_rain(ghcn_id: str) -> pd.Series:
    df = pd.read_csv(URL.format(id=ghcn_id), usecols=["DATE", "PRCP", "PRCP_ATTRIBUTES"],
                     parse_dates=["DATE"], index_col="DATE", low_memory=False)
    # attributes: measurement, quality, source, time
    quality = df["PRCP_ATTRIBUTES"].fillna("").str.split(",").str[1].fillna("")
    rain = (df["PRCP"] / 10).where(quality == "")
    rain = rain[(rain.index.year >= FIRST_YEAR) & rain.index.month.isin(MONTHS)]
    print(f"  {ghcn_id}: {rain.notna().sum():,} days, {int((quality != '').sum())} QC-flagged values dropped")
    return rain


def main() -> None:
    columns = {}
    for icao, ghcn_id in STATIONS.items():
        print(f"{icao} ({ghcn_id}) ...", flush=True)
        columns[icao] = daily_rain(ghcn_id)
    out = pd.DataFrame(columns).rename_axis("date").sort_index()
    out.to_csv(OUT_PATH)
    print(f"{len(out):,} days -> {OUT_PATH.relative_to(OUT_PATH.parent.parent)}")


if __name__ == "__main__":
    main()
