"""Group FIRMS detections into discrete fire events (spatio-temporal DBSCAN)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import geopandas as gpd
import numpy as np
from sklearn.cluster import DBSCAN


@dataclass
class FireEvent:
    event_id: int
    n_detections: int
    start: date
    end: date
    bbox: list[float]  # buffered (west, south, east, north), EPSG:4326
    total_frp: float
    max_frp: float
    centroid: tuple[float, float]  # (lon, lat)

    @property
    def duration_days(self) -> int:
        return (self.end - self.start).days + 1


def cluster(gdf: gpd.GeoDataFrame, eps_km: float = 3.0, eps_days: float = 3.0,
            min_samples: int = 5) -> gpd.GeoDataFrame:
    """Add an ``event_id`` column (-1 = noise).

    Detections are scaled so that ``eps_km`` in space and ``eps_days`` in time both map
    to a DBSCAN distance of 1, so two detections join the same event when they are
    roughly within 3 km and 3 days of a chain of other detections.
    """
    gdf = gdf.copy()
    if gdf.empty:
        gdf["event_id"] = []
        return gdf
    utm = gdf.estimate_utm_crs()
    xy = gdf.to_crs(utm).geometry
    t = (gdf["acq_date"] - gdf["acq_date"].min()).dt.days.to_numpy(float)
    X = np.column_stack([xy.x / 1000 / eps_km, xy.y / 1000 / eps_km, t / eps_days])
    gdf["event_id"] = DBSCAN(eps=1.0, min_samples=min_samples).fit_predict(X)
    return gdf


def summarise(gdf: gpd.GeoDataFrame, buffer_km: float = 5.0, min_detections: int = 20) -> list[FireEvent]:
    """One :class:`FireEvent` per cluster, largest first."""
    events = []
    if "event_id" not in gdf:
        gdf = cluster(gdf)
    utm = gdf.estimate_utm_crs() if len(gdf) else None
    for eid, g in gdf[gdf.event_id >= 0].groupby("event_id"):
        if len(g) < min_detections:
            continue
        box = g.to_crs(utm).total_bounds
        poly = gpd.GeoSeries.from_xy([box[0], box[2]], [box[1], box[3]], crs=utm).buffer(buffer_km * 1000)
        w, s, e, n = poly.to_crs(4326).total_bounds
        events.append(FireEvent(
            event_id=int(eid), n_detections=len(g),
            start=g.acq_date.min().date(), end=g.acq_date.max().date(),
            bbox=[round(float(v), 4) for v in (w, s, e, n)],
            total_frp=float(g.frp.sum()), max_frp=float(g.frp.max()),
            centroid=(float(g.longitude.mean()), float(g.latitude.mean())),
        ))
    return sorted(events, key=lambda ev: ev.n_detections, reverse=True)
