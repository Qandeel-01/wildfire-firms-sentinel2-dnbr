"""Machine-learning baseline: random-forest burned/unburned classifier vs the dNBR threshold.

Labels come from the reference perimeter, which contains unburned islands, so both
methods are scored against the same (noisy) labels. Evaluation uses *spatial block*
hold-out (checkerboard of 2 km blocks) to avoid inflated scores from autocorrelation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

FEATURES = ["nbr_pre", "nbr_post", "dnbr", "rbr", "rdnbr", "post_B04", "post_B8A", "post_B12",
            "pre_B8A", "pre_B12"]


def feature_stack(idx: xr.Dataset, pre: xr.Dataset, post: xr.Dataset) -> xr.Dataset:
    ds = idx[["nbr_pre", "nbr_post", "dnbr", "rbr", "rdnbr"]].copy()
    for b in ("B04", "B8A", "B12"):
        ds[f"post_{b}"] = post[b]
    for b in ("B8A", "B12"):
        ds[f"pre_{b}"] = pre[b]
    return ds


def _blocks(shape: tuple[int, int], res_m: float, block_m: float = 2000) -> np.ndarray:
    n = max(1, int(block_m / res_m))
    yy, xx = np.indices(shape)
    return ((yy // n) + (xx // n)) % 2  # 0 = train, 1 = test


def compare(stack: xr.Dataset, truth: xr.DataArray, res_m: float, dnbr_threshold: float = 0.1,
            max_train: int = 200_000, seed: int = 0, block_m: float = 2000) -> tuple[pd.DataFrame, RandomForestClassifier]:
    X = np.stack([stack[f].values for f in FEATURES], axis=-1)
    y = truth.values.astype(bool)
    ok = np.all(np.isfinite(X), axis=-1)
    split = _blocks(y.shape, res_m, block_m)
    rng = np.random.default_rng(seed)

    tr = np.flatnonzero((ok & (split == 0)).ravel())
    if tr.size > max_train:
        tr = rng.choice(tr, max_train, replace=False)
    te = np.flatnonzero((ok & (split == 1)).ravel())
    if tr.size == 0 or te.size == 0:
        raise ValueError("spatial blocks left an empty train or test split; use a smaller block_m")
    Xf, yf = X.reshape(-1, len(FEATURES)), y.ravel()

    rf = RandomForestClassifier(n_estimators=150, max_depth=18, min_samples_leaf=5, n_jobs=-1,
                                class_weight="balanced", random_state=seed)
    rf.fit(Xf[tr], yf[tr])
    pred_rf = np.zeros(te.size, bool)
    for s in range(0, te.size, 1_000_000):
        pred_rf[s:s + 1_000_000] = rf.predict(Xf[te[s:s + 1_000_000]])
    pred_thr = Xf[te, FEATURES.index("dnbr")] >= dnbr_threshold
    yt = yf[te]

    def row(name, p):
        return {"method": name, "precision": precision_score(yt, p), "recall": recall_score(yt, p),
                "f1": f1_score(yt, p), "test_pixels": int(te.size)}

    res = pd.DataFrame([row(f"dNBR >= {dnbr_threshold}", pred_thr), row("Random forest", pred_rf)])
    res.attrs["importance"] = dict(zip(FEATURES, rf.feature_importances_.round(4).tolist(), strict=True))
    return res.round(4), rf
