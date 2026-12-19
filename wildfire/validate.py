"""Accuracy assessment against reference perimeters (NIFC) and MTBS severity rasters."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import rioxarray
import xarray as xr

from .severity import perimeter_mask, pixel_area_ha

# MTBS thematic (dnbr6) codes
MTBS_NAMES = {1: "Unburned-Low", 2: "Low", 3: "Moderate", 4: "High", 5: "Increased greenness"}
# our class index -> MTBS code
OURS_TO_MTBS = {0: 5, 1: 5, 2: 1, 3: 2, 4: 3, 5: 3, 6: 4}


def _metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    tn = int(np.sum(~pred & ~truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    oa = (tp + tn) / max(tp + fp + fn + tn, 1)
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / max(tp + fp + fn + tn, 1) ** 2
    kappa = (oa - pe) / (1 - pe) if pe < 1 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "f1": f1, "iou": iou, "overall_accuracy": oa, "kappa": kappa}


def burned_area_accuracy(burned: xr.DataArray, perimeter: gpd.GeoDataFrame,
                         reference_acres: float | None = None) -> dict:
    """Pixel-level agreement between a burned mask and the reference perimeter.

    Evaluated over all valid pixels of the analysis extent. Note that official
    perimeters include unburned islands, so recall < 1 is expected even for a perfect map.
    """
    valid = burned.notnull().values if burned.dtype != bool else np.ones(burned.shape, bool)
    truth = perimeter_mask(burned, perimeter).values
    pred = burned.fillna(False).values.astype(bool)
    m = _metrics(pred[valid], truth[valid])
    px = pixel_area_ha(burned)
    m["mapped_burned_ha"] = float(pred[valid].sum() * px)
    m["mapped_burned_inside_perimeter_ha"] = float((pred & truth)[valid].sum() * px)
    m["reference_perimeter_ha"] = float(perimeter.to_crs(perimeter.estimate_utm_crs()).area.sum() / 1e4)
    if reference_acres:
        m["reference_reported_ha"] = float(reference_acres) * 0.404686
    return m


def severity_vs_mtbs(classes: xr.DataArray, mtbs_path: str) -> tuple[pd.DataFrame, dict]:
    """Confusion matrix of our classes (collapsed to MTBS codes) against an MTBS dnbr6 raster."""
    ref = rioxarray.open_rasterio(mtbs_path, masked=False).squeeze(drop=True)
    ref = ref.rio.reproject_match(classes, resampling=0)  # nearest
    ours = np.vectorize(lambda c: OURS_TO_MTBS.get(int(c), 0))(classes.values)
    r = ref.values
    ok = np.isin(r, list(MTBS_NAMES)) & (ours > 0)
    codes = sorted(MTBS_NAMES)
    cm = pd.crosstab(pd.Series(r[ok], name="MTBS"), pd.Series(ours[ok], name="This study"))
    cm = cm.reindex(index=codes, columns=codes, fill_value=0)
    cm.index = [MTBS_NAMES[c] for c in cm.index]
    cm.columns = [MTBS_NAMES[c] for c in cm.columns]
    total = cm.values.sum()
    oa = np.trace(cm.values) / total if total else 0.0
    pe = (cm.values.sum(0) * cm.values.sum(1)).sum() / total**2 if total else 0.0
    return cm, {"overall_accuracy": float(oa), "kappa": float((oa - pe) / (1 - pe)) if pe < 1 else 0.0,
                "n_pixels": int(total)}
