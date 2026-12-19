import numpy as np
import pytest
import xarray as xr
from conftest import grid

from wildfire import severity


def test_nbr_formula_and_zero_denominator():
    ds = xr.Dataset({"B8A": grid(np.array([[0.4, 0.0]], "float32")), "B12": grid(np.array([[0.1, 0.0]], "float32"))})
    n = severity.nbr(ds).values
    assert n[0, 0] == pytest.approx(0.6)
    assert np.isnan(n[0, 1])


def test_classify_key_benson_bins():
    vals = np.array([[-0.5, -0.2, 0.0, 0.2, 0.3, 0.5, 0.9, np.nan]], "float32")
    cls = severity.classify(grid(vals)).values[0]
    assert cls.tolist() == [0, 1, 2, 3, 4, 5, 6, 255]


def test_classify_boundaries_are_lower_inclusive():
    cls = severity.classify(grid(np.array([[0.1, 0.27, 0.44, 0.66]], "float32"))).values[0]
    assert cls.tolist() == [3, 4, 5, 6]


def test_offset_from_unburned_ring(scene):
    nbr_pre, nbr_post, _, perim = scene
    raw = nbr_pre - nbr_post  # unburned ring ~ +0.02
    off = severity.offset(raw, perim, inner_m=100, outer_m=400)
    assert off == pytest.approx(0.02, abs=0.005)


def test_indices_rbr_rdnbr(scene):
    nbr_pre, nbr_post, burned, _ = scene
    idx = severity.indices(nbr_pre, nbr_post, 0.0)
    d = idx.dnbr.values
    assert np.allclose(idx.rbr.values, d / (nbr_pre.values + 1.001))
    assert np.allclose(idx.rdnbr.values, d / np.sqrt(np.abs(nbr_pre.values)))
    assert d[burned].mean() > 0.7 and abs(d[~burned].mean()) < 0.05


def test_area_table_inside_perimeter(scene):
    nbr_pre, nbr_post, burned, perim = scene
    idx = severity.indices(nbr_pre, nbr_post)
    cls = severity.classify(idx.dnbr)
    inside = severity.perimeter_mask(idx.dnbr, perim)
    assert inside.values.sum() == burned.sum()
    t = severity.area_table(cls, inside)
    px_ha = 20 * 20 / 1e4
    assert t.area_ha.sum() == pytest.approx(burned.sum() * px_ha)
    assert t.set_index("class").loc["High", "area_ha"] == pytest.approx(burned.sum() * px_ha)


def test_pixel_area_requires_projected_crs():
    da = grid(np.zeros((2, 2), "float32")).rio.write_crs(4326)
    with pytest.raises(ValueError):
        severity.pixel_area_ha(da)


def test_water_mask_flags_water_in_either_period():
    # pixel 0: land both dates; 1: water pre only (lake dried); 2: water post only
    pre = xr.Dataset({"B03": grid(np.array([[0.05, 0.08, 0.05]], "float32")),
                      "B8A": grid(np.array([[0.30, 0.02, 0.30]], "float32"))})
    post = xr.Dataset({"B03": grid(np.array([[0.05, 0.30, 0.08]], "float32")),
                       "B8A": grid(np.array([[0.30, 0.35, 0.02]], "float32"))})
    assert severity.water_mask(pre, post).values[0].tolist() == [False, True, True]


def test_nonvegetated_mask():
    pre = xr.Dataset({"B04": grid(np.array([[0.05, 0.30]], "float32")),
                      "B8A": grid(np.array([[0.40, 0.32]], "float32"))})  # NDVI 0.78 vs 0.03
    assert severity.nonvegetated_mask(pre).values[0].tolist() == [False, True]
