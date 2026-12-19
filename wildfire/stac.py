"""Sentinel-2 L2A cloud-masked median composites from Microsoft Planetary Computer."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rioxarray  # noqa: F401  (registers .rio)
import xarray as xr
from odc.stac import configure_rio
from odc.stac import load as odc_load
from shapely.geometry import box

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
# SCL classes to drop: no-data, saturated/defective, cloud shadow, cloud medium/high, cirrus, snow
BAD_SCL = [0, 1, 3, 8, 9, 10, 11]
BANDS = ["B02", "B03", "B04", "B8A", "B12"]

# Thousands of HTTP range reads per composite: retry transient blob errors, and if a
# tile still fails, skip it (fail_on_error=False) so the median uses the other scenes.
configure_rio(cloud_defaults=True, GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="2",
              GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES")


def catalog() -> pystac_client.Client:
    """Unsigned client: asset URLs are signed lazily at read time (see ``_sign``)."""
    return pystac_client.Client.open(STAC_URL)


def _sign(url: str) -> str:
    """Sign a blob URL when GDAL opens it.

    Planetary Computer SAS tokens expire ~45 min after issue, but a 20 m composite of a
    large fire can read for over an hour. Signing per read (planetary_computer caches the
    token and refreshes it near expiry) keeps every read valid.
    """
    return planetary_computer.sign_url(url.split("?", 1)[0])


LOAD_KW = {"fail_on_error": False, "groupby": "solar_day", "patch_url": _sign}


def utm_epsg(bbox: list[float]) -> int:
    return gpd.GeoSeries([box(*bbox)], crs=4326).estimate_utm_crs().to_epsg()


def search(bbox: list[float], window: str, max_cloud: float = 40, per_tile: int = 4,
           cat: pystac_client.Client | None = None) -> list:
    """Clearest ``per_tile`` scenes per MGRS tile *and relative orbit* in ``window``.

    Grouping by orbit matters: a tile at a swath edge can be 70%+ no-data in one orbit
    and complete in another, and ranking by cloud alone would pick only the partial one.
    Reprocessed duplicates of the same acquisition are collapsed to the newest one.
    """
    cat = cat or catalog()
    items = list(cat.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=window,
                            query={"eo:cloud_cover": {"lt": max_cloud}}).items())
    latest: dict[tuple, object] = {}
    for it in items:
        k = (it.properties["s2:mgrs_tile"], it.datetime.date())
        if k not in latest or it.properties.get("s2:generation_time", "") > latest[k].properties.get(
                "s2:generation_time", ""):
            latest[k] = it
    by_tile = defaultdict(list)
    for it in latest.values():
        by_tile[(it.properties["s2:mgrs_tile"], it.properties.get("sat:relative_orbit"))].append(it)
    chosen = []
    for tile_items in by_tile.values():
        tile_items.sort(key=lambda i: (i.properties["eo:cloud_cover"],
                                       i.properties.get("s2:nodata_pixel_percentage", 0)))
        chosen += tile_items[:per_tile]
    if not chosen:
        raise RuntimeError(f"No Sentinel-2 scenes < {max_cloud}% cloud in {window}; widen the window.")
    return chosen


def _offsets(ds: xr.Dataset, items: list) -> xr.DataArray:
    """Per-time BOA_ADD_OFFSET: processing baseline >= 04.00 (Jan 2022+) adds +1000 to DNs."""
    times = pd.to_datetime(ds.time.values)
    stamps = [(pd.Timestamp(i.datetime).tz_localize(None),
               float(i.properties.get("s2:processing_baseline", "0") or 0) >= 4.0) for i in items]
    vals = []
    for t in times:
        same_day = [new for (dt, new) in stamps if abs((dt - t).total_seconds()) < 12 * 3600]
        vals.append(1000.0 if any(same_day) else 0.0)
    return xr.DataArray(np.array(vals, "float32"), coords={"time": ds.time}, dims="time")


def composite(items: list, bbox: list[float], resolution: int = 20, epsg: int | None = None,
              bands: list[str] | None = None, chunk: int = 2048, min_valid: float = 0.5) -> xr.Dataset:
    """Cloud/shadow-masked median surface reflectance (0-1) on a common UTM grid.

    Returns a lazy (dask) Dataset with the requested bands plus ``valid_count``. After
    ``.compute()`` call :func:`check_valid` - read failures are skipped, not raised.
    """
    bands = bands or BANDS
    epsg = epsg or utm_epsg(bbox)
    ds = odc_load(items, bands=bands + ["SCL"], bbox=bbox, crs=f"EPSG:{epsg}", resolution=resolution,
                  **LOAD_KW, chunks={"x": chunk, "y": chunk}, resampling={"SCL": "nearest",
                                                                                  "*": "bilinear"})
    off = _offsets(ds, items)
    valid = ~ds["SCL"].isin(BAD_SCL)
    out = {}
    for b in bands:
        raw = ds[b].astype("float32")
        refl = ((raw - off).clip(min=0) / 10_000).where(valid & (raw > 0))
        out[b] = refl.chunk({"time": -1}).median("time", skipna=True)
    res = xr.Dataset(out)
    res["valid_count"] = valid.sum("time").astype("int16")
    res.attrs["min_valid_fraction"] = min_valid
    res = res.rio.write_crs(f"EPSG:{epsg}")
    res.attrs["n_scenes"] = int(ds.sizes["time"])
    res.attrs["scene_ids"] = ",".join(sorted(i.id for i in items))
    return res


def composite_for_grid(items: list, like: xr.DataArray, bands: list[str]) -> xr.Dataset:
    """Same as :func:`composite` but snapped to an existing grid (for recovery time series)."""
    from odc.geo.xr import ODCExtensionDa  # noqa: F401  (registers .odc accessor)

    ds = odc_load(items, bands=bands + ["SCL"], geobox=like.odc.geobox, **LOAD_KW,
                  chunks={"x": 2048, "y": 2048}, resampling={"SCL": "nearest", "*": "bilinear"})
    off = _offsets(ds, items)
    valid = ~ds["SCL"].isin(BAD_SCL)
    out = {b: ((ds[b].astype("float32") - off).clip(min=0) / 10_000).where(valid & (ds[b] > 0))
           .chunk({"time": -1}).median("time", skipna=True) for b in bands}
    return xr.Dataset(out)


def load_static(collection: str, asset: str, like: xr.DataArray, prefer_year: int | None = None,
                resampling: str = "nearest") -> xr.DataArray:
    """Load a static layer (ESA WorldCover, Copernicus DEM) onto the dNBR grid."""
    from odc.geo.xr import ODCExtensionDa  # noqa: F401

    bbox = list(like.rio.transform_bounds(4326))
    items = list(catalog().search(collections=[collection], bbox=bbox).items())
    if not items:
        raise RuntimeError(f"No {collection} items for {bbox}")
    if prefer_year is not None and any(i.datetime for i in items):
        years = sorted({i.datetime.year for i in items if i.datetime})
        before = [y for y in years if y < prefer_year]
        pick = before[-1] if before else years[0]
        items = [i for i in items if i.datetime and i.datetime.year == pick]
    ds = odc_load(items, bands=[asset], geobox=like.odc.geobox, resampling=resampling, fail_on_error=False, patch_url=_sign,
                  chunks={"x": 2048, "y": 2048})
    return ds[asset].max("time") if collection == "esa-worldcover" else ds[asset].mean("time")


def check_valid(ds: xr.Dataset, label: str, band: str = "B8A") -> float:
    """Fraction of finite pixels; raise if below ``ds.attrs['min_valid_fraction']``.

    Individual failed tile reads are tolerated (``fail_on_error=False``), so a network
    outage would otherwise silently produce an empty composite.
    """
    frac = float(np.isfinite(ds[band].values).mean())
    need = ds.attrs.get("min_valid_fraction", 0.5)
    if frac < need:
        raise RuntimeError(f"{label} composite only {frac:.0%} valid (< {need:.0%}): reads failed or "
                           "the window is too cloudy. Check connectivity and rerun.")
    return frac


def cached_composite(items: list, bbox: list[float], resolution: int, epsg: int,
                     cache_dir: str | Path = "cache/composites") -> xr.Dataset:
    """:func:`composite` computed once and stored as one compressed GeoTIFF per band.

    The key covers scene IDs, extent, resolution and CRS, so any change in the inputs
    produces a new entry. The entry is written to a temporary folder and renamed only
    when complete, so an interrupted run never leaves a half-written cache behind.
    A 20 m composite of a large fire takes ~30 min to download.
    """
    import json
    import shutil

    key = "|".join(sorted(i.id for i in items)) + f"|{bbox}|{resolution}|{epsg}"
    path = Path(cache_dir) / f"s2_{resolution}m_{hashlib.sha1(key.encode()).hexdigest()[:16]}"
    if (path / "attrs.json").exists():
        attrs = json.loads((path / "attrs.json").read_text())
        ds = xr.Dataset({v: rioxarray.open_rasterio(path / f"{v}.tif", masked=False).squeeze("band", drop=True).load()
                         for v in attrs.pop("_vars")})
        ds["valid_count"] = ds["valid_count"].astype("int16")
        ds.attrs.update(attrs)
        return ds.rio.write_crs(f"EPSG:{epsg}")
    ds = composite(items, bbox, resolution, epsg).compute()
    check_valid(ds, "composite")  # never cache a broken composite
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for v in ds.data_vars:
        ds[v].astype("float32").rio.write_crs(f"EPSG:{epsg}").rio.to_raster(
            tmp / f"{v}.tif", compress="DEFLATE", predictor=3, tiled=True)
    (tmp / "attrs.json").write_text(json.dumps({**ds.attrs, "_vars": list(ds.data_vars)}))
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)
    return ds


