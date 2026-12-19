"""Post-fire vegetation recovery: same-season NBR composites for the years after the fire."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import xarray as xr

from . import stac
from .severity import CLASS_NAMES, nbr


def track(nbr_pre: xr.DataArray, classes: xr.DataArray, within: xr.DataArray, post_window: str,
          years: int, bbox: list[float], max_cloud: float = 40, per_tile: int = 3) -> pd.DataFrame:
    """Median NBR per severity class for the post-fire season in each of the next ``years`` years.

    ``recovery_pct`` = (NBR_t - NBR_post0) / (NBR_pre - NBR_post0) * 100 per class,
    i.e. how much of the NBR lost to the fire has come back.
    """
    start, end = (date.fromisoformat(s) for s in post_window.split("/"))
    cat = stac.catalog()
    rows = []
    pre_by_class = {}
    cls = classes.values
    inside = within.values
    for k in range(len(CLASS_NAMES)):
        sel = inside & (cls == k)
        pre_by_class[k] = float(np.nanmedian(nbr_pre.values[sel])) if sel.any() else np.nan
    for y in range(0, years + 1):
        try:
            w = f"{start.replace(year=start.year + y)}/{end.replace(year=end.year + y)}"
        except ValueError:  # Feb 29
            w = f"{start.replace(year=start.year + y, day=28)}/{end.replace(year=end.year + y, day=28)}"
        if date.fromisoformat(w.split("/")[0]) > date.today():
            break
        try:
            items = stac.search(bbox, w, max_cloud, per_tile, cat=cat)
        except RuntimeError:
            continue
        comp = stac.composite_for_grid(items, nbr_pre, ["B8A", "B12"]).compute()
        n = nbr(comp).values
        for k in range(len(CLASS_NAMES)):
            sel = inside & (cls == k)
            if sel.sum() < 50:
                continue
            rows.append({"years_after": y, "window": w, "class": CLASS_NAMES[k],
                         "median_nbr": float(np.nanmedian(n[sel])), "pre_nbr": pre_by_class[k]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    base = df[df.years_after == 0].set_index("class").median_nbr
    df["recovery_pct"] = [
        100 * (r.median_nbr - base.get(r["class"], np.nan)) / (r.pre_nbr - base.get(r["class"], np.nan))
        if r.pre_nbr - base.get(r["class"], np.nan) > 0.02 else np.nan
        for _, r in df.iterrows()]
    return df
