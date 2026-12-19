import numpy as np
import xarray as xr
from conftest import grid

from wildfire import ml, severity


def test_rf_and_threshold_on_separable_scene(scene):
    nbr_pre, nbr_post, burned, perim = scene
    idx = severity.indices(nbr_pre, nbr_post)
    n = burned.shape[0]
    rng = np.random.default_rng(0)

    def band(v_burn, v_ok):
        return grid(np.where(burned, v_burn, v_ok).astype("float32") + rng.normal(0, 0.005, (n, n)).astype("float32"))

    pre = xr.Dataset({"B8A": band(0.3, 0.3), "B12": band(0.1, 0.1)})
    post = xr.Dataset({"B04": band(0.08, 0.05), "B8A": band(0.15, 0.3), "B12": band(0.25, 0.1)})
    stack = ml.feature_stack(idx, pre, post)
    truth = severity.perimeter_mask(idx.dnbr, perim)
    # small blocks so both train and test halves contain burned pixels
    res, rf = ml.compare(stack, truth, res_m=20, block_m=200)
    assert set(res.method) == {"dNBR >= 0.1", "Random forest"}
    assert (res.f1 > 0.95).all()
    assert abs(sum(res.attrs["importance"].values()) - 1) < 1e-3
