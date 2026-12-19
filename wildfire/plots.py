"""Figures. Every function saves to ``path`` (PNG, 200 dpi) and returns the Figure."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib_scalebar.scalebar import ScaleBar  # noqa: E402

from .severity import CLASS_BOUNDS, CLASS_COLORS, CLASS_NAMES  # noqa: E402

SEV_CMAP = mcolors.ListedColormap(CLASS_COLORS)
SEV_NORM = mcolors.BoundaryNorm(np.arange(-0.5, len(CLASS_NAMES) + 0.5), SEV_CMAP.N)
CREDIT = "Sentinel-2 L2A (Microsoft Planetary Computer) | NASA FIRMS | NIFC"


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fig


def _extent(da: xr.DataArray):
    t = da.rio.transform()
    h, w = da.shape[-2:]
    return [t.c, t.c + t.a * w, t.f + t.e * h, t.f]


def rgb(ds: xr.Dataset, bands=("B04", "B03", "B02"), pct=(2, 98)) -> np.ndarray:
    arr = np.dstack([ds[b].values for b in bands]).astype("float32")
    lo, hi = np.nanpercentile(arr, pct)
    return np.nan_to_num(np.clip((arr - lo) / (hi - lo), 0, 1))


def _cartography(ax):
    ax.add_artist(ScaleBar(1, location="lower left", box_alpha=0.7))
    ax.annotate("N", xy=(0.95, 0.95), xytext=(0.95, 0.85), xycoords="axes fraction", ha="center",
                fontsize=13, fontweight="bold", arrowprops={"arrowstyle": "-|>", "color": "k"})
    ax.set_xticks([])
    ax.set_yticks([])


def _outline(ax, perimeter, crs, **kw):
    if perimeter is not None and len(perimeter):
        perimeter.to_crs(crs).boundary.plot(ax=ax, color=kw.pop("color", "black"), linewidth=kw.pop("lw", 1.0),
                                            **kw)


def daily_detections(fires: gpd.GeoDataFrame, title: str, path=None):
    fig, ax = plt.subplots(figsize=(10, 4))
    names = {"N": "VIIRS S-NPP", "N20": "VIIRS NOAA-20", "N21": "VIIRS NOAA-21", "1": "VIIRS NOAA-20",
             "Terra": "MODIS Terra", "Aqua": "MODIS Aqua", "T": "MODIS Terra", "A": "MODIS Aqua"}
    sat = fires["satellite"].astype(str).map(lambda s: names.get(s, s))
    daily = fires.groupby([fires.acq_date.dt.date, sat]).size().unstack(fill_value=0)
    daily.plot(ax=ax, marker="o", ms=3)
    ax.set_ylabel("Detections / day")
    ax.set_xlabel("")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(title="Satellite")
    return _save(fig, path)


def progression(prog: gpd.GeoDataFrame, fires: gpd.GeoDataFrame, background: xr.Dataset, perimeter,
                title: str, path=None):
    crs = background.rio.crs
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(rgb(background), extent=_extent(background["B04"]))
    p = prog.to_crs(crs).iloc[::-1]  # draw latest (largest) first
    days = pd.to_datetime(p["date"])
    norm = mcolors.Normalize(days.min().value, days.max().value)
    cmap = plt.get_cmap("plasma")
    for geom, d in zip(p.geometry, days, strict=True):
        gpd.GeoSeries([geom], crs=crs).plot(ax=ax, color=cmap(norm(d.value)), alpha=0.55, linewidth=0)
    _outline(ax, perimeter, crs, color="white", lw=1.2)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, shrink=0.6)
    ticks = np.linspace(days.min().value, days.max().value, 5)
    cb.set_ticks(ticks)
    cb.set_ticklabels([pd.Timestamp(int(t)).strftime("%d %b") for t in ticks])
    cb.set_label("Date reached (from FIRMS detections)")
    _cartography(ax)
    ax.set_title(title, fontweight="bold")
    ax.text(0.99, -0.03, CREDIT, transform=ax.transAxes, ha="right", fontsize=7, color="grey")
    return _save(fig, path)


def before_after(pre: xr.Dataset, post: xr.Dataset, labels: tuple[str, str], path=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 13))
    ext = _extent(pre["B04"])
    for ax, ds, lab in zip(axes[0], (pre, post), labels, strict=True):
        ax.imshow(rgb(ds), extent=ext)
        ax.set_title(f"True colour - {lab}")
        _cartography(ax)
    for ax, ds, lab in zip(axes[1], (pre, post), labels, strict=True):
        ax.imshow(rgb(ds, ("B12", "B8A", "B04")), extent=ext)
        ax.set_title(f"SWIR false colour (B12/B8A/B04) - {lab}")
        _cartography(ax)
    fig.tight_layout()
    return _save(fig, path)


def severity_map(classes: xr.DataArray, perimeter, title: str, path=None):
    fig, ax = plt.subplots(figsize=(10, 10))
    data = np.ma.masked_equal(classes.values, 255)
    ax.imshow(data, cmap=SEV_CMAP, norm=SEV_NORM, extent=_extent(classes), interpolation="nearest")
    _outline(ax, perimeter, classes.rio.crs, label="Reference perimeter")
    handles = [Patch(color=c, label=n) for c, n in zip(CLASS_COLORS, CLASS_NAMES, strict=True)]
    handles.append(Patch(facecolor="white", edgecolor="0.6", label="Masked (water / non-vegetated)"))
    handles.append(Patch(facecolor="none", edgecolor="black", label="NIFC perimeter"))
    ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9, title="dNBR severity")
    _cartography(ax)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.text(0.99, -0.03, CREDIT, transform=ax.transAxes, ha="right", fontsize=7, color="grey")
    return _save(fig, path)


def continuous_map(da: xr.DataArray, perimeter, title: str, label: str, vmin=0, vmax=0.6,
                   cmap="inferno_r", path=None):
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(da.values, cmap=cmap, vmin=vmin, vmax=vmax, extent=_extent(da))
    _outline(ax, perimeter, da.rio.crs)
    fig.colorbar(im, ax=ax, shrink=0.6, label=label)
    _cartography(ax)
    ax.set_title(title, fontweight="bold")
    return _save(fig, path)


def histogram(dnbr: xr.DataArray, within: xr.DataArray | None, title: str, path=None):
    v = dnbr.values if within is None else dnbr.values[within.values]
    v = v[np.isfinite(v)]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(v, bins=150, range=(-0.5, 1.3), color="0.45")
    for b in CLASS_BOUNDS[1:-1]:
        ax.axvline(b, color="firebrick", ls="--", lw=0.8)
    ax.set_xlabel("dNBR (offset-corrected)")
    ax.set_ylabel("Pixels")
    ax.set_title(title)
    return _save(fig, path)


def area_bars(table: pd.DataFrame, title: str, path=None):
    t = table[table.area_ha > 0]
    colors = [CLASS_COLORS[CLASS_NAMES.index(c)] for c in t["class"]]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(t["class"], t.area_ha, color=colors, edgecolor="k")
    for i, v in enumerate(t.area_ha):
        ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Area (ha)")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return _save(fig, path)


def growth(prog: pd.DataFrame, wx: pd.DataFrame | None, title: str, path=None):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(pd.to_datetime(prog["date"]), prog["growth_ha"], color="firebrick", alpha=0.75, label="Daily growth (ha)")
    ax.set_ylabel("Daily growth (ha)")
    ax2 = ax.twinx()
    ax2.plot(pd.to_datetime(prog["date"]), prog["area_ha"], color="k", label="Cumulative area (ha)")
    ax2.set_ylabel("Cumulative area (ha)")
    if wx is not None and len(wx):
        ax3 = ax.twinx()
        ax3.spines["right"].set_position(("axes", 1.1))
        ax3.plot(pd.to_datetime(wx["date"]), wx["vapour_pressure_deficit_max"], color="tab:blue", lw=1,
                 label="VPD max (kPa)")
        ax3.set_ylabel("VPD max (kPa)", color="tab:blue")
    ax.set_title(title)
    fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.92), fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def recovery_curve(rec: pd.DataFrame, title: str, path=None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cls, g in rec.groupby("class"):
        if cls in ("Unburned",) or cls.startswith("Enhanced"):
            continue
        ax.plot(g.years_after, g.median_nbr, marker="o", label=cls, color=CLASS_COLORS[CLASS_NAMES.index(cls)])
    ax.set_xlabel("Years after fire")
    ax.set_ylabel("Median NBR")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return _save(fig, path)


def dashboard(post: xr.Dataset, classes, table, prog, perimeter, title, path=None):
    fig = plt.figure(figsize=(16, 11))
    fig.suptitle(title, fontsize=15, fontweight="bold")
    a1 = fig.add_subplot(2, 2, 1)
    a1.imshow(rgb(post, ("B12", "B8A", "B04")), extent=_extent(post["B04"]))
    _outline(a1, perimeter, post.rio.crs, color="white")
    a1.set_title("(a) Post-fire SWIR false colour")
    _cartography(a1)
    a2 = fig.add_subplot(2, 2, 2)
    a2.imshow(np.ma.masked_equal(classes.values, 255), cmap=SEV_CMAP, norm=SEV_NORM, extent=_extent(classes),
              interpolation="nearest")
    _outline(a2, perimeter, classes.rio.crs)
    a2.set_title("(b) Burn severity (dNBR)")
    _cartography(a2)
    a3 = fig.add_subplot(2, 2, 3)
    a3.plot(pd.to_datetime(prog["date"]), prog["area_ha"], color="firebrick")
    a3.set_ylabel("Cumulative area (ha)")
    a3.set_title("(c) Fire growth from FIRMS detections")
    a3.grid(alpha=0.3)
    a4 = fig.add_subplot(2, 2, 4)
    t = table[table.area_ha > 0]
    a4.bar(t["class"], t.area_ha, color=[CLASS_COLORS[CLASS_NAMES.index(c)] for c in t["class"]], edgecolor="k")
    a4.set_ylabel("ha")
    a4.set_title("(d) Area by severity inside perimeter")
    a4.tick_params(axis="x", rotation=25)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, path)
