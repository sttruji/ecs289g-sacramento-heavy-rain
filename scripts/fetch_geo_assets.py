"""
Download and filter real geospatial assets for Sacramento heavy-rain visualizations.

Outputs in data/geo/:
    viirs_ar_2022_12_31.jpg   NASA Suomi-NPP VIIRS True-Color snapshot of the
                              Dec 31, 2022 New Year's Eve Sacramento Atmospheric River
                              (BBOX: lat 24..46 N, lon -145..-114 W, EPSG:4326)
    western_states.geojson    Natural Earth 1:10m CA, NV, OR, AZ state polygons
    western_states.shp        ESRI Shapefile (.shp/.shx/.dbf) of CA, NV, OR, AZ
    ca_hydrology.geojson      Natural Earth 1:10m rivers & lakes in CA/NV window
    ca_rivers.shp             ESRI Shapefile of filtered California/Nevada rivers
    stations.shp              ESRI Point Shapefile of the 8 project NOAA stations

Usage:
    .venv/bin/python scripts/fetch_geo_assets.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import shapefile

ROOT = Path(__file__).resolve().parent.parent
GEO_DIR = ROOT / "data" / "geo"

VIIRS_URL = (
    "https://wvs.earthdata.nasa.gov/api/v1/snapshot?"
    "REQUEST=GetSnapshot&TIME=2022-12-31&BBOX=24,-145,46,-114&CRS=EPSG:4326"
    "&LAYERS=VIIRS_SNPP_CorrectedReflectance_TrueColor&FORMAT=image/jpeg&WIDTH=1550&HEIGHT=1100"
)
NE_BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson"
STATES_URL = f"{NE_BASE}/ne_10m_admin_1_states_provinces.geojson"
RIVERS_URL = f"{NE_BASE}/ne_10m_rivers_lake_centerlines.geojson"
LAKES_URL = f"{NE_BASE}/ne_10m_lakes.geojson"

STATIONS_META = [
    ("KSAC", "Sacramento Executive Airport", "Target", -121.49, 38.51),
    ("KSFO", "San Francisco International Airport", "Required", -122.38, 37.62),
    ("KSCK", "Stockton Metropolitan Airport", "Optional", -121.24, 37.89),
    ("KSJC", "San Jose International Airport", "Optional", -121.93, 37.36),
    ("KSMX", "Santa Maria Public Airport", "Optional", -120.46, 34.90),
    ("KSMF", "Sacramento International Airport", "Excluded", -121.59, 38.70),
    ("KOAK", "Oakland International Airport", "Excluded", -122.22, 37.72),
    ("KEKA", "Eureka Woodley Island", "Excluded", -124.17, 40.80),
]


def download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ECS289G-Group5/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def iter_coords(geom: dict):
    gtype = geom["type"]
    coords = geom["coordinates"]
    if gtype == "Point":
        yield coords
    elif gtype in ("LineString", "MultiPoint"):
        for pt in coords:
            yield pt
    elif gtype in ("Polygon", "MultiLineString"):
        for part in coords:
            for pt in part:
                yield pt
    elif gtype == "MultiPolygon":
        for poly in coords:
            for ring in poly:
                for pt in ring:
                    yield pt


def bbox_intersects(geom: dict, lon_min: float, lat_min: float, lon_max: float, lat_max: float) -> bool:
    xs, ys = [], []
    for pt in iter_coords(geom):
        xs.append(pt[0])
        ys.append(pt[1])
    if not xs:
        return False
    return not (max(xs) < lon_min or min(xs) > lon_max or max(ys) < lat_min or min(ys) > lat_max)


def write_polygon_shp(path: Path, features: list[dict], fields: list[tuple[str, str]]) -> None:
    w = shapefile.Writer(str(path), shapeType=shapefile.POLYGON)
    for fname, ftype in fields:
        w.field(fname, ftype, size=64)
    for feat in features:
        geom = feat["geometry"]
        props = feat["properties"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        rings = []
        for poly in polys:
            for ring in poly:
                rings.append([[pt[0], pt[1]] for pt in ring])
        w.poly(rings)
        w.record(*(str(props.get(fn, ""))[:64] for fn, _ in fields))
    w.close()


def write_line_shp(path: Path, features: list[dict]) -> None:
    w = shapefile.Writer(str(path), shapeType=shapefile.POLYLINE)
    w.field("NAME", "C", size=64)
    w.field("KIND", "C", size=32)
    for feat in features:
        geom = feat["geometry"]
        props = feat["properties"]
        if geom["type"] == "LineString":
            parts = [[[pt[0], pt[1]] for pt in geom["coordinates"]]]
        elif geom["type"] == "MultiLineString":
            parts = [[[pt[0], pt[1]] for pt in line] for line in geom["coordinates"]]
        else:
            continue
        w.line(parts)
        w.record(str(props.get("name", ""))[:64], str(props.get("featurecla", "River"))[:32])
    w.close()


def write_stations_shp(path: Path) -> None:
    w = shapefile.Writer(str(path), shapeType=shapefile.POINT)
    w.field("ICAO", "C", size=8)
    w.field("NAME", "C", size=64)
    w.field("ROLE", "C", size=16)
    for icao, name, role, lon, lat in STATIONS_META:
        w.point(lon, lat)
        w.record(icao, name, role)
    w.close()


def main() -> None:
    GEO_DIR.mkdir(parents=True, exist_ok=True)

    # 1. NASA VIIRS Atmospheric River snapshot (2022-12-31)
    viirs_path = GEO_DIR / "viirs_ar_2022_12_31.jpg"
    if not viirs_path.exists() or viirs_path.stat().st_size < 100_000:
        print("Downloading NASA VIIRS 2022-12-31 Atmospheric River snapshot...")
        viirs_path.write_bytes(download_bytes(VIIRS_URL))
    print(f"OK {viirs_path.name} ({viirs_path.stat().st_size / 1024:.1f} KB)")

    # 2. Natural Earth 1:10m Western US states
    states_gj_path = GEO_DIR / "western_states.geojson"
    states_shp_path = GEO_DIR / "western_states.shp"
    if not states_gj_path.exists() or not states_shp_path.exists():
        print("Downloading Natural Earth 1:10m states/provinces...")
        raw_states = json.loads(download_bytes(STATES_URL).decode("utf-8"))
        keep = [
            f for f in raw_states["features"]
            if f["properties"].get("adm0_a3") == "USA"
            and f["properties"].get("name") in {"California", "Nevada", "Oregon", "Arizona"}
        ]
        # Keep only compact properties
        compact = [
            {"type": "Feature", "properties": {"name": f["properties"]["name"], "postal": f["properties"].get("postal", "")}, "geometry": f["geometry"]}
            for f in keep
        ]
        states_gj_path.write_text(json.dumps({"type": "FeatureCollection", "features": compact}), encoding="utf-8")
        write_polygon_shp(states_shp_path, compact, [("name", "C"), ("postal", "C")])
    print(f"OK {states_gj_path.name} & {states_shp_path.name}")

    # 3. Natural Earth 1:10m Rivers & Lakes filtered to CA/NV bbox
    hydro_gj_path = GEO_DIR / "ca_hydrology.geojson"
    rivers_shp_path = GEO_DIR / "ca_rivers.shp"
    if not hydro_gj_path.exists() or not rivers_shp_path.exists():
        print("Downloading Natural Earth 1:10m rivers & lakes...")
        raw_rivers = json.loads(download_bytes(RIVERS_URL).decode("utf-8"))
        raw_lakes = json.loads(download_bytes(LAKES_URL).decode("utf-8"))
        rivers = [
            {"type": "Feature", "properties": {"name": f["properties"].get("name", ""), "featurecla": "River"}, "geometry": f["geometry"]}
            for f in raw_rivers["features"]
            if bbox_intersects(f["geometry"], -125.0, 34.0, -118.0, 42.5)
        ]
        lakes = [
            {"type": "Feature", "properties": {"name": f["properties"].get("name", ""), "featurecla": "Lake"}, "geometry": f["geometry"]}
            for f in raw_lakes["features"]
            if bbox_intersects(f["geometry"], -125.0, 34.0, -118.0, 42.5)
        ]
        hydro_gj_path.write_text(json.dumps({"type": "FeatureCollection", "features": rivers + lakes}), encoding="utf-8")
        write_line_shp(rivers_shp_path, rivers)
    print(f"OK {hydro_gj_path.name} & {rivers_shp_path.name}")

    # 4. Stations shapefile
    stations_shp_path = GEO_DIR / "stations.shp"
    write_stations_shp(stations_shp_path)
    print(f"OK {stations_shp_path.name}")


if __name__ == "__main__":
    main()
