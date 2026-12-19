"""What controls severity? Land cover (ESA WorldCover), terrain (Copernicus DEM) and fire weather."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import requests
import xarray as xr

from . import stac
from .severity import pixel_area_ha

WORLDCOVER = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
              60: "Bare / sparse", 70: "Snow and ice", 80: "Water", 90: "Herbaceous wetland",
              95: "Mangroves", 100: "Moss and lichen"}
OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARS = ["temperature_2m_max", "relative_humidity_2m_min", "wind_speed_10m_max",
                "wind_gusts_10m_max", "precipitation_sum", "vapour_pressure_deficit_max"]


def landcover(like: xr.DataArray, fire_year: int) -> xr.DataArray:
    """Pre-fire ESA WorldCover classes on the dNBR grid."""
    return stac.load_static("esa-worldcover", "map", like, prefer_year=fire_year).compute()


def terrain(like: xr.DataArray) -> xr.Dataset:
    """Elevation (m), slope (deg) and aspect (deg, 0 = north) on the dNBR grid."""
    dem = stac.load_static("cop-dem-glo-30", "data", like, resampling="bilinear").compute().astype("float32")
    rx, ry = like.rio.resolution()
    dzdy, dzdx = np.gradient(dem.values, abs(ry), abs(rx))
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    # rows increase southwards, so north-facing = positive dz/drow
    aspect = (np.degrees(np.arctan2(-dzdx, dzdy)) + 360) % 360
    c = {"y": like.y, "x": like.x}
    return xr.Dataset({"elevation": dem, "slope": (("y", "x"), slope), "aspect": (("y", "x"), aspect)},
                      coords=c)


def severity_by_landcover(dnbr: xr.DataArray, classes: xr.DataArray, lc: xr.DataArray,
                          within: xr.DataArray) -> pd.DataFrame:
    from .severity import CLASS_NAMES

    px = pixel_area_ha(dnbr)
    df = pd.DataFrame({"lc": lc.values[within.values].ravel(), "cls": classes.values[within.values].ravel(),
                       "dnbr": dnbr.values[within.values].ravel()})
    df = df[(df.cls != 255) & np.isfinite(df.dnbr)]
    df["landcover"] = df.lc.map(WORLDCOVER).fillna("Other")
    tab = pd.crosstab(df.landcover, df.cls).reindex(columns=range(len(CLASS_NAMES)), fill_value=0) * px
    tab.columns = CLASS_NAMES
    tab["total_ha"] = tab.sum(1)
    tab["mean_dnbr"] = df.groupby("landcover").dnbr.mean()
    tab["pct_high"] = 100 * tab["High"] / tab["total_ha"]
    return tab.sort_values("total_ha", ascending=False).round(2)


def severity_by_terrain(dnbr: xr.DataArray, terr: xr.Dataset, within: xr.DataArray) -> dict[str, pd.DataFrame]:
    m = within.values & np.isfinite(dnbr.values)
    d = pd.DataFrame({"dnbr": dnbr.values[m], "elevation": terr.elevation.values[m],
                      "slope": terr.slope.values[m], "aspect": terr.aspect.values[m]})
    out = {}
    out["slope"] = d.groupby(pd.cut(d.slope, [0, 5, 10, 20, 30, 45, 90]), observed=True).dnbr.describe()[
        ["count", "mean", "50%"]]
    asp = pd.cut(d.aspect, [0, 45, 135, 225, 315, 360], labels=["N", "E", "S", "W", "N2"],
                 include_lowest=True).astype(str).replace("N2", "N")
    out["aspect"] = d.groupby(asp).dnbr.describe()[["count", "mean", "50%"]]
    out["elevation"] = d.groupby(pd.qcut(d.elevation, 6, duplicates="drop"), observed=True).dnbr.describe()[
        ["count", "mean", "50%"]]
    out["spearman"] = d.corr(method="spearman")[["dnbr"]].drop("dnbr")
    return out


def weather(lon: float, lat: float, start: date, end: date) -> pd.DataFrame:
    """Daily ERA5-based fire weather from the free Open-Meteo archive API (no key)."""
    r = requests.get(OPEN_METEO, params={"latitude": lat, "longitude": lon, "start_date": start.isoformat(),
                                         "end_date": end.isoformat(), "daily": ",".join(WEATHER_VARS),
                                         "timezone": "auto"}, timeout=60)
    r.raise_for_status()
    d = pd.DataFrame(r.json()["daily"])
    d["date"] = pd.to_datetime(d.pop("time")).dt.date
    return d


def weather_vs_growth(wx: pd.DataFrame, progression: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between daily weather and daily growth / detections."""
    p = pd.DataFrame({"date": progression["date"], "growth_ha": progression["growth_ha"],
                      "new_detections": progression["n_new"]})
    j = wx.merge(p, on="date", how="inner")
    if len(j) < 5:
        return pd.DataFrame()
    return j.drop(columns="date").corr(method="spearman")[["growth_ha", "new_detections"]].drop(
        ["growth_ha", "new_detections"]).round(3)
