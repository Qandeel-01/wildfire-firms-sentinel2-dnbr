"""Fire perimeters: daily progression from hotspots, burned-area polygons from dNBR,
and reference perimeters from NIFC (WFIGS / Interagency history)."""

from __future__ import annotations

from datetime import datetime, timezone

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely
import xarray as xr
from affine import Affine
from rasterio import features
from scipy import ndimage

from .firms import FOOTPRINT_M

NIFC = "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services"
WFIGS = f"{NIFC}/WFIGS_Interagency_Perimeters/FeatureServer/0/query"  # 2021 onwards
HISTORY = f"{NIFC}/InterAgencyFirePerimeterHistory_All_Years_View/FeatureServer/0/query"  # pre-2021


# --------------------------------------------------------------------------- progression
def _disk(r: int) -> np.ndarray:
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx**2 + yy**2) <= r**2


def daily_progression(gdf: gpd.GeoDataFrame, cell_m: float = 200, close_m: float = 1500) -> gpd.GeoDataFrame:
    """Cumulative fire-affected area for each day from active-fire detections.

    Raster method (in the spirit of NASA FEDS): detections are burned into a ``cell_m``
    grid with their sensor footprint (VIIRS 375 m, MODIS 1 km); the cumulative mask is
    closed with a ``close_m`` disk to bridge gaps between scan lines, then OR-ed with the
    previous day, so the area can only grow. Returns one row per day with area (ha),
    daily growth (ha) and an approximate spread rate (change in equivalent-circle radius).
    """
    if gdf.empty:
        return gpd.GeoDataFrame(columns=["date", "geometry"], geometry="geometry", crs=4326)
    utm = gdf.estimate_utm_crs()
    g = gdf.to_crs(utm)
    pad = close_m + 2 * max(FOOTPRINT_M.values())
    x0, y0, x1, y1 = g.total_bounds
    x0, y1 = x0 - pad, y1 + pad
    w = int(np.ceil((x1 + pad - x0) / cell_m))
    h = int(np.ceil((y1 - (y0 - pad)) / cell_m))
    col = ((g.geometry.x - x0) // cell_m).astype(int).to_numpy()
    row = ((y1 - g.geometry.y) // cell_m).astype(int).to_numpy()
    inst = g["instrument"].fillna("VIIRS").to_numpy()
    disks = {k: _disk(max(1, round(r / cell_m))) for k, r in FOOTPRINT_M.items()}
    close = _disk(max(1, round(close_m / cell_m)))
    transform = Affine(cell_m, 0, x0, 0, -cell_m, y1)

    raw = np.zeros((h, w), bool)
    prev = np.zeros((h, w), bool)
    rows = []
    day_idx = g["acq_date"].dt.normalize().to_numpy()
    n_cum = 0
    for day in np.unique(day_idx):
        sel = day_idx == day
        n_cum += int(sel.sum())
        for k, disk in disks.items():
            m = sel & (inst == k)
            if not m.any():
                continue
            pts = np.zeros((h, w), bool)
            pts[row[m], col[m]] = True
            raw |= ndimage.binary_dilation(pts, structure=disk)
        cur = ndimage.binary_closing(raw, structure=close) | raw | prev
        prev = cur
        geoms = [shapely.geometry.shape(geom) for geom, v in
                 features.shapes(cur.astype("uint8"), mask=cur, transform=transform) if v == 1]
        rows.append({"date": pd.Timestamp(day).date(), "n_cumulative": n_cum, "n_new": int(sel.sum()),
                     "area_ha": float(cur.sum() * cell_m**2 / 1e4),
                     "geometry": shapely.MultiPolygon(geoms) if len(geoms) > 1 else geoms[0]})
    prog = gpd.GeoDataFrame(rows, geometry="geometry", crs=utm)
    prog["growth_ha"] = prog["area_ha"].diff().fillna(prog["area_ha"])
    r_km = np.sqrt(prog["area_ha"] * 1e4 / np.pi) / 1000
    prog["spread_km_day"] = r_km.diff().fillna(r_km)
    return prog.to_crs(4326)


# --------------------------------------------------------------------------- dNBR polygons
def burned_polygons(dnbr: xr.DataArray, threshold: float = 0.1, min_area_ha: float = 5.0,
                    hotspots: gpd.GeoDataFrame | None = None, hotspot_buffer_m: float = 2000) -> gpd.GeoDataFrame:
    """Polygonise ``dnbr >= threshold`` into burned-area polygons.

    A morphological opening removes speckle; polygons smaller than ``min_area_ha`` are
    dropped; if ``hotspots`` are given, only polygons within ``hotspot_buffer_m`` of a
    detection are kept (removes harvest / phenology false positives).
    """
    mask = (dnbr >= threshold).fillna(False).to_numpy()
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)))
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3)))
    transform = dnbr.rio.transform()
    crs = dnbr.rio.crs
    shapes = [shapely.geometry.shape(geom) for geom, val in
              features.shapes(mask.astype("uint8"), mask=mask, transform=transform) if val == 1]
    polys = gpd.GeoDataFrame(geometry=shapes, crs=crs)
    polys["area_ha"] = polys.area / 1e4 if len(polys) else []
    if polys.empty:
        return polys
    polys = polys[polys.area_ha >= min_area_ha]
    if hotspots is not None and len(hotspots):
        near = hotspots.to_crs(crs).buffer(hotspot_buffer_m).union_all()
        polys = polys[polys.intersects(near)]
    return polys.reset_index(drop=True)


# --------------------------------------------------------------------------- NIFC reference
def _query(url: str, where: str, out_fields: str, geometry: bool = True) -> gpd.GeoDataFrame:
    params = {"where": where, "outFields": out_fields, "returnGeometry": str(geometry).lower(),
              "outSR": 4326, "f": "geojson"}
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    data = r.json()
    if "error" in data:
        raise RuntimeError(f"NIFC query failed: {data['error']}")
    if not data.get("features"):
        return gpd.GeoDataFrame(geometry=[], crs=4326)
    return gpd.GeoDataFrame.from_features(data["features"], crs=4326)


def nifc_perimeter(incident: str, year: int, state: str | None = None) -> gpd.GeoDataFrame:
    """Final perimeter for a named incident (largest polygon matching name + year)."""
    name = incident.strip().upper().replace("'", "''")
    if year >= 2021:
        where = (f"UPPER(poly_IncidentName) = '{name}' AND attr_FireDiscoveryDateTime >= DATE '{year}-01-01' "
                 f"AND attr_FireDiscoveryDateTime < DATE '{year + 1}-01-01'")
        if state:
            where += f" AND attr_POOState = 'US-{state.upper()}'"
        gdf = _query(WFIGS, where, "poly_IncidentName,poly_GISAcres,attr_FireDiscoveryDateTime,"
                                   "attr_ContainmentDateTime,attr_POOState")
        if not gdf.empty:
            gdf = gdf.rename(columns={"poly_IncidentName": "incident", "poly_GISAcres": "gis_acres",
                                      "attr_FireDiscoveryDateTime": "discovered",
                                      "attr_ContainmentDateTime": "contained", "attr_POOState": "state"})
    else:
        gdf = _query(HISTORY, f"UPPER(INCIDENT) = '{name}' AND FIRE_YEAR_INT = {year}",
                     "INCIDENT,GIS_ACRES,FIRE_YEAR_INT")
        if not gdf.empty:
            gdf = gdf.rename(columns={"INCIDENT": "incident", "GIS_ACRES": "gis_acres"})
    if gdf.empty:
        raise LookupError(f"No NIFC perimeter for {incident!r} {year}")
    gdf["gis_acres"] = gdf["gis_acres"].fillna(0)
    best = gdf.sort_values("gis_acres", ascending=False).iloc[[0]].copy()
    for col in ("discovered", "contained"):
        if col in best and pd.notna(best[col].iloc[0]):
            best[col] = datetime.fromtimestamp(best[col].iloc[0] / 1000, tz=timezone.utc).date().isoformat()
    return best.reset_index(drop=True)


def nifc_large_fires(year: int, min_acres: float = 50_000, state: str | None = None) -> pd.DataFrame:
    """Catalogue of large fires (WFIGS, 2021+) for batch processing; no geometry."""
    where = (f"poly_GISAcres >= {min_acres} AND attr_FireDiscoveryDateTime >= DATE '{year}-01-01' "
             f"AND attr_FireDiscoveryDateTime < DATE '{year + 1}-01-01'")
    if state:
        where += f" AND attr_POOState = 'US-{state.upper()}'"
    gdf = _query(WFIGS, where, "poly_IncidentName,poly_GISAcres,attr_FireDiscoveryDateTime,"
                               "attr_ContainmentDateTime,attr_POOState", geometry=True)
    if gdf.empty:
        return pd.DataFrame()
    out = pd.DataFrame({
        "incident": gdf["poly_IncidentName"].str.strip(),
        "acres": gdf["poly_GISAcres"],
        "state": gdf["attr_POOState"].str.replace("US-", ""),
        "discovered": pd.to_datetime(gdf["attr_FireDiscoveryDateTime"], unit="ms").dt.date,
        "contained": pd.to_datetime(gdf["attr_ContainmentDateTime"], unit="ms").dt.date,
        "bbox": [list(np.round(b, 4)) for b in gdf.geometry.bounds.to_numpy()],
    })
    return out.sort_values("acres", ascending=False).drop_duplicates("incident").reset_index(drop=True)


def load_perimeter(source: str, incident: str | None = None, year: int | None = None,
                   state: str | None = None) -> gpd.GeoDataFrame:
    """``source`` = "nifc" or a path/URL readable by geopandas."""
    if source == "nifc":
        if not (incident and year):
            raise ValueError("nifc perimeter needs nifc_incident and nifc_year")
        return nifc_perimeter(incident, year, state)
    return gpd.read_file(source).to_crs(4326)
