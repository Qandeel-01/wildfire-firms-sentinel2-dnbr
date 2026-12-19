import numpy as np
import pytest

from wildfire import events, perimeters, severity, validate


def test_cluster_separates_two_fires_and_noise(detections):
    g = events.cluster(detections)
    ids = set(g.event_id) - {-1}
    assert len(ids) == 2
    assert g.iloc[-1].event_id == -1  # isolated detection is noise


def test_summarise_events(detections):
    evs = events.summarise(events.cluster(detections), buffer_km=2, min_detections=10)
    assert len(evs) == 2
    e = evs[0]
    assert e.n_detections == 90
    assert e.duration_days == 6
    w, s, east, n = e.bbox
    assert w < e.centroid[0] < east and s < e.centroid[1] < n


def test_daily_progression_is_monotonic(detections):
    one = events.cluster(detections)
    one = one[one.event_id == one.event_id.iloc[0]]
    prog = perimeters.daily_progression(one)
    assert len(prog) == 6
    assert (np.diff(prog.area_ha) >= -1e-6).all()
    assert prog.growth_ha.sum() == pytest.approx(prog.area_ha.iloc[-1])


def test_burned_polygons_and_validation(scene):
    nbr_pre, nbr_post, burned, perim = scene
    idx = severity.indices(nbr_pre, nbr_post)
    polys = perimeters.burned_polygons(idx.dnbr, 0.1, min_area_ha=1)
    assert len(polys) == 1
    assert polys.area_ha.iloc[0] == pytest.approx(burned.sum() * 0.04, rel=0.02)

    cls = severity.classify(idx.dnbr)
    m = validate.burned_area_accuracy(cls.isin(severity.BURNED_CLASSES).where(cls != 255), perim)
    assert m["f1"] > 0.99 and m["iou"] > 0.98
