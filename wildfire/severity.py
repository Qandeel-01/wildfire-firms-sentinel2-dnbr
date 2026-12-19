"""Burn-severity indices (NBR, dNBR, RBR, RdNBR), classification and area statistics."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from rasterio import features

# Key & Benson (2006) dNBR classes, including enhanced regrowth.
CLASS_BOUNDS = [-np.inf, -0.251, -0.101, 0.1, 0.27, 0.44, 0.66, np.inf]
CLASS_NAMES = ["Enhanced regrowth (high)", "Enhanced regrowth (low)", "Unburned", "Low",
               "Moderate-low", "Moderate-high", "High"]
CLASS_COLORS = ["#1a9850", "#91cf60", "#d9ef8b", "#ffffbf", "#fdae61", "#f46d43", "#a50026"]
BURNED_CLASSES = [3, 4, 5, 6]  # Low and above


def nbr(ds: xr.Dataset, nir: str = "B8A", swir: str = "B12") -> xr.DataArray:
    a, b = ds[nir], ds[swir]
    denom = a + b
    return ((a - b) / denom).where(denom > 0).rename("nbr")


def water_mask(pre: xr.Dataset, post: xr.Dataset, threshold: float = 0.0) -> xr.DataArray:
    """True where either period is open water (McFeeters NDWI = (G - NIR) / (G + NIR) > 0).

    dNBR is meaningless over water: a lake that dries into a bright playa between the
    two dates (e.g. Honey Lake, Dixie 2021) otherwise shows up as "high severity".
    """
    def ndwi(ds):
        g, n = ds["B03"], ds["B8A"]
        return ((g - n) / (g + n)).where((g + n) > 0)

    return ((ndwi(pre) > threshold) | (ndwi(post) > threshold)).fillna(False).rename("water")


def nonvegetated_mask(pre: xr.DataArray | xr.Dataset, threshold: float = 0.15) -> xr.DataArray:
    """True where pre-fire NDVI < ``threshold`` (bare soil, playas, rock, built-up).

    Burn severity needs vegetation to burn. On Dixie 2021, 99.99% of pixels mapped as
    burned inside the perimeter had pre-fire NDVI >= 0.15, while dry playas outside it
    (e.g. Honey Lake) produced spurious high dNBR.
    """
    r, n = pre["B04"], pre["B8A"]
    ndvi = ((n - r) / (n + r)).where((n + r) > 0)
    return (ndvi < threshold).fillna(False).rename("nonvegetated")


def perimeter_mask(like: xr.DataArray, perimeter: gpd.GeoDataFrame, buffer_m: float = 0) -> xr.DataArray:
    """Boolean raster: True inside ``perimeter`` (optionally buffered, may be negative)."""
    geoms = perimeter.to_crs(like.rio.crs).geometry
    if buffer_m:
        geoms = geoms.buffer(buffer_m)
    inside = features.geometry_mask(list(geoms), out_shape=like.shape[-2:], transform=like.rio.transform(),
                                    invert=True)
    return xr.DataArray(inside, coords={"y": like.y, "x": like.x}, dims=("y", "x"))


def offset(dnbr: xr.DataArray, perimeter: gpd.GeoDataFrame | None, inner_m: float = 500,
           outer_m: float = 3000) -> float:
    """dNBR offset (Miller & Thode 2007): median dNBR in an unburned ring outside the fire.

    Removes the phenology / illumination difference between the pre and post scenes.
    Falls back to the median of near-zero pixels when no perimeter is available.
    """
    if perimeter is not None and len(perimeter):
        ring = perimeter_mask(dnbr, perimeter, outer_m) & ~perimeter_mask(dnbr, perimeter, inner_m)
        vals = dnbr.where(ring).values
    else:
        vals = dnbr.where(abs(dnbr) < 0.1).values
    vals = vals[np.isfinite(vals)]
    return float(np.median(vals)) if vals.size > 100 else 0.0


def indices(nbr_pre: xr.DataArray, nbr_post: xr.DataArray, dnbr_offset: float = 0.0) -> xr.Dataset:
    dnbr = (nbr_pre - nbr_post) - dnbr_offset
    rbr = dnbr / (nbr_pre + 1.001)  # Parks et al. 2014
    rdnbr = dnbr / np.sqrt(np.abs(nbr_pre).clip(min=0.001))  # Miller & Thode 2007
    out = xr.Dataset({"nbr_pre": nbr_pre, "nbr_post": nbr_post, "dnbr": dnbr, "rbr": rbr, "rdnbr": rdnbr})
    out.attrs["dnbr_offset"] = dnbr_offset
    return out


def classify(dnbr: xr.DataArray) -> xr.DataArray:
    """Class index 0..6 (see CLASS_NAMES); 255 = no data."""
    vals = dnbr.values
    # compare in the data's own precision so a float32 0.44 lands in the 0.44 class
    bins = np.asarray(CLASS_BOUNDS[1:-1], dtype=vals.dtype if vals.dtype.kind == "f" else "float64")
    cls = (np.digitize(vals, bins)).astype("uint8")
    cls[~np.isfinite(vals)] = 255
    out = xr.DataArray(cls, coords=dnbr.coords, dims=dnbr.dims, name="severity_class")
    return out.rio.write_crs(dnbr.rio.crs).rio.write_nodata(255)


def pixel_area_ha(da: xr.DataArray) -> float:
    if not da.rio.crs or not da.rio.crs.is_projected:
        raise ValueError("pixel area needs a projected CRS")
    rx, ry = da.rio.resolution()
    return abs(rx * ry) / 10_000


def area_table(classes: xr.DataArray, within: xr.DataArray | None = None) -> pd.DataFrame:
    """Hectares per class, optionally only inside a boolean mask (e.g. the fire perimeter)."""
    c = classes.values
    if within is not None:
        c = np.where(within.values, c, 255)
    px = pixel_area_ha(classes)
    counts = np.bincount(c[c != 255].ravel(), minlength=len(CLASS_NAMES))[: len(CLASS_NAMES)]
    df = pd.DataFrame({"class": CLASS_NAMES, "pixels": counts, "area_ha": counts * px})
    total = df.area_ha.sum()
    df["percent"] = 100 * df.area_ha / total if total else 0.0
    return df
