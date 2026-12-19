import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rioxarray  # noqa: F401
import xarray as xr
from shapely.geometry import box

EPSG = 32610
RES = 20.0
X0, Y0 = 600_000.0, 4_450_000.0


def grid(values: np.ndarray, name="v") -> xr.DataArray:
    h, w = values.shape
    x = X0 + RES * (np.arange(w) + 0.5)
    y = Y0 - RES * (np.arange(h) + 0.5)
    return xr.DataArray(values, coords={"y": y, "x": x}, dims=("y", "x"), name=name).rio.write_crs(EPSG)


@pytest.fixture
def scene():
    """100x100 px scene; a 40x40 px burned square (rows/cols 30..69)."""
    rng = np.random.default_rng(0)
    n = 100
    burned = np.zeros((n, n), bool)
    burned[30:70, 30:70] = True
    nbr_pre = grid(np.full((n, n), 0.55, "float32") + rng.normal(0, 0.01, (n, n)).astype("float32"))
    post_vals = np.where(burned, -0.2, 0.53).astype("float32") + rng.normal(0, 0.01, (n, n)).astype("float32")
    nbr_post = grid(post_vals)
    # perimeter polygon exactly around the burned square
    perim = gpd.GeoDataFrame(geometry=[box(X0 + 30 * RES, Y0 - 70 * RES, X0 + 70 * RES, Y0 - 30 * RES)], crs=EPSG)
    return nbr_pre, nbr_post, burned, perim


@pytest.fixture
def detections():
    """Two synthetic fires 100 km apart plus noise, in California."""
    rng = np.random.default_rng(1)
    rows = []
    for lon0, lat0, day0 in ((-121.0, 40.0, 0), (-120.0, 39.0, 5)):
        for d in range(6):
            for _ in range(15):
                rows.append({"longitude": lon0 + d * 0.01 + rng.normal(0, 0.005),
                             "latitude": lat0 + rng.normal(0, 0.005),
                             "acq_date": pd.Timestamp("2021-07-14") + pd.Timedelta(days=day0 + d),
                             "frp": float(rng.uniform(5, 300)), "instrument": "VIIRS", "satellite": "N"})
    rows.append({"longitude": -118.0, "latitude": 37.0, "acq_date": pd.Timestamp("2021-07-20"), "frp": 2.0,
                 "instrument": "MODIS", "satellite": "Terra"})
    df = pd.DataFrame(rows)
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs=4326)
