"""NASA FIRMS active-fire downloads (archive + near-real-time), chunked and cached.

The FIRMS area API returns at most 5 days per request starting at ``date``.  For a
historical fire we therefore loop over 5-day chunks and, for each sensor, pick the
standard-processing (``*_SP``) archive when it covers the chunk, otherwise ``*_NRT``.
"""

from __future__ import annotations

import hashlib
import io
import time
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

API = "https://firms.modaps.eosdis.nasa.gov/api"
MAX_DAYS = 5
CACHE_DIR = Path("cache/firms")

# sensor -> (archive product, near-real-time product)
SENSORS = {
    "VIIRS_SNPP": ("VIIRS_SNPP_SP", "VIIRS_SNPP_NRT"),
    "VIIRS_NOAA20": ("VIIRS_NOAA20_SP", "VIIRS_NOAA20_NRT"),
    "VIIRS_NOAA21": ("VIIRS_NOAA21_SP", "VIIRS_NOAA21_NRT"),
    "MODIS": ("MODIS_SP", "MODIS_NRT"),
}

# nominal pixel footprint radius (m) used when buffering detections into areas
FOOTPRINT_M = {"VIIRS": 187.5, "MODIS": 500.0}


class FirmsError(RuntimeError):
    pass


def _get(url: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=90)
        except requests.RequestException as e:  # network hiccup
            if attempt == retries - 1:
                raise FirmsError(str(e)) from e
            time.sleep(2**attempt)
            continue
        text = r.text.strip()
        if r.status_code == 200 and not text.lower().startswith(("invalid", "error")):
            return text
        if r.status_code in (429, 500, 502, 503) and attempt < retries - 1:
            time.sleep(2 ** (attempt + 1))
            continue
        raise FirmsError(f"FIRMS HTTP {r.status_code}: {text[:200]}")
    raise FirmsError("unreachable")


@lru_cache(maxsize=4)
def availability(key: str) -> pd.DataFrame:
    """Date coverage of every FIRMS product (data_id, min_date, max_date)."""
    df = pd.read_csv(io.StringIO(_get(f"{API}/data_availability/csv/{key}/ALL")))
    df["min_date"] = pd.to_datetime(df["min_date"]).dt.date
    df["max_date"] = pd.to_datetime(df["max_date"]).dt.date
    return df.set_index("data_id")


def _product_for(key: str, sensor: str, start: date, end: date) -> str | None:
    """Prefer the archive product if it covers [start, end], else NRT, else None."""
    av = availability(key)
    for product in SENSORS[sensor]:
        if product in av.index:
            row = av.loc[product]
            if row.min_date <= end and row.max_date >= start:
                return product
    return None


def area(key: str, product: str, bbox: list[float], start: date, days: int = MAX_DAYS,
         use_cache: bool = True) -> pd.DataFrame:
    """One FIRMS area request (<= 5 days starting at ``start``)."""
    if not 1 <= days <= MAX_DAYS:
        raise ValueError(f"days must be 1..{MAX_DAYS}")
    w, s, e, n = bbox
    url = f"{API}/area/csv/{key}/{product}/{w},{s},{e},{n}/{days}/{start.isoformat()}"
    cache = None
    if use_cache and start + timedelta(days=days) < date.today() - timedelta(days=3):
        # only cache windows that can no longer change
        h = hashlib.sha1(url.replace(key, "KEY").encode()).hexdigest()[:16]
        cache = CACHE_DIR / f"{product}_{h}.csv"
        if cache.exists():
            try:
                return pd.read_csv(cache)
            except pd.errors.EmptyDataError:  # cached empty window
                return pd.DataFrame()
    text = _get(url)
    df = pd.read_csv(io.StringIO(text)) if text and "\n" in text else pd.DataFrame()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    return df


def _normalise(df: pd.DataFrame, product: str) -> pd.DataFrame:
    """Harmonise MODIS/VIIRS columns into one schema."""
    if df.empty:
        return df
    df = df.copy()
    df["product"] = product
    df["instrument"] = "MODIS" if product.startswith("MODIS") else "VIIRS"
    if "bright_ti4" in df:
        df["brightness"] = df["bright_ti4"]
    # confidence: VIIRS uses l/n/h, MODIS 0-100 -> map both onto low/nominal/high
    conf = df["confidence"]
    if pd.api.types.is_numeric_dtype(conf):
        df["confidence_class"] = pd.cut(conf, [-1, 29, 79, 100], labels=["low", "nominal", "high"]).astype(str)
    else:
        df["confidence_class"] = conf.astype(str).str.lower().map(
            {"l": "low", "n": "nominal", "h": "high"}).fillna("nominal")
    df["acq_date"] = pd.to_datetime(df["acq_date"])
    hhmm = df["acq_time"].astype(int).astype(str).str.zfill(4)
    df["acq_datetime"] = pd.to_datetime(df["acq_date"].dt.strftime("%Y-%m-%d") + " " + hhmm,
                                        format="%Y-%m-%d %H%M", utc=True)
    keep = ["latitude", "longitude", "acq_date", "acq_datetime", "satellite", "instrument", "product",
            "brightness", "frp", "confidence", "confidence_class", "daynight", "scan", "track"]
    return df[[c for c in keep if c in df]]


def fetch(key: str, bbox: list[float], start: date, end: date,
          sensors: list[str] | None = None, drop_low_confidence: bool = True,
          verbose: bool = True) -> gpd.GeoDataFrame:
    """All detections in ``bbox`` between ``start`` and ``end`` (inclusive) for the given sensors."""
    sensors = sensors or ["VIIRS_SNPP", "VIIRS_NOAA20", "MODIS"]
    frames = []
    for sensor in sensors:
        n = 0
        d = start
        while d <= end:
            days = min(MAX_DAYS, (end - d).days + 1)
            product = _product_for(key, sensor, d, d + timedelta(days=days - 1))
            if product:
                df = _normalise(area(key, product, bbox, d, days), product)
                if len(df):
                    frames.append(df)
                    n += len(df)
            d += timedelta(days=days)
        if verbose:
            print(f"  {sensor:13s}: {n:6d} detections")
    if not frames:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=4326)
    fires = pd.concat(frames, ignore_index=True)
    fires = fires[(fires.acq_date.dt.date >= start) & (fires.acq_date.dt.date <= end)]
    if drop_low_confidence:
        fires = fires[fires.confidence_class != "low"]
    fires = fires.drop_duplicates(subset=["latitude", "longitude", "acq_datetime", "product"])
    return gpd.GeoDataFrame(fires.reset_index(drop=True),
                            geometry=gpd.points_from_xy(fires.longitude, fires.latitude), crs=4326)


def recent(key: str, bbox: list[float], days: int = 1, sensors: list[str] | None = None) -> gpd.GeoDataFrame:
    """Near-real-time detections for the last ``days`` days plus today (alerting).

    FIRMS dates are UTC and the current day fills in through the day, so the window
    always reaches back ``days`` full days.
    """
    today = datetime.now(timezone.utc).date()
    return fetch(key, bbox, today - timedelta(days=days), today, sensors=sensors, verbose=False)
