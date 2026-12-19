from datetime import date

import pandas as pd
import pytest

from wildfire import firms
from wildfire.config import FireConfig


def test_extended_assessment_windows():
    c = FireConfig(name="x", bbox=[0, 0, 1, 1], fire_start="2021-07-14", fire_end="2021-10-25")
    assert c.windows() == ("2021-05-30/2021-07-13", "2022-05-30/2022-07-13")


def test_initial_assessment_windows():
    c = FireConfig(name="x", bbox=[0, 0, 1, 1], fire_start="2021-07-14", fire_end="2021-10-25",
                   assessment="initial")
    assert c.windows()[1] == "2021-11-01/2022-01-08"


def test_extended_skips_year_if_fire_still_burning():
    # pre window anniversary (2021-05-30) is before the fire ended (2021-06-30): go to 2022
    c = FireConfig(name="x", bbox=[0, 0, 1, 1], fire_start="2020-07-14", fire_end="2021-06-30")
    assert c.windows()[1].startswith("2022-05-30")


def test_slug():
    assert FireConfig(name="Dixie 2021", bbox=[0, 0, 1, 1], fire_start="2021-01-01",
                      fire_end="2021-01-02").slug == "dixie_2021"


def test_area_rejects_bad_day_range():
    with pytest.raises(ValueError):
        firms.area("k", "VIIRS_SNPP_SP", [0, 0, 1, 1], date(2021, 1, 1), days=10)


def test_product_choice_prefers_archive(monkeypatch):
    av = pd.DataFrame({"data_id": ["VIIRS_SNPP_SP", "VIIRS_SNPP_NRT"],
                       "min_date": [date(2012, 1, 20), date(2026, 10, 1)],
                       "max_date": [date(2026, 9, 30), date(2026, 12, 18)]}).set_index("data_id")
    monkeypatch.setattr(firms, "availability", lambda key: av)
    assert firms._product_for("k", "VIIRS_SNPP", date(2021, 8, 1), date(2021, 8, 5)) == "VIIRS_SNPP_SP"
    assert firms._product_for("k", "VIIRS_SNPP", date(2026, 12, 1), date(2026, 12, 5)) == "VIIRS_SNPP_NRT"
    assert firms._product_for("k", "VIIRS_SNPP", date(2000, 1, 1), date(2000, 1, 5)) is None


def test_normalise_viirs_and_modis():
    v = pd.DataFrame({"latitude": [1.0], "longitude": [2.0], "bright_ti4": [330.0], "acq_date": ["2021-08-01"],
                      "acq_time": [945], "satellite": ["N"], "confidence": ["h"], "frp": [10.0],
                      "daynight": ["D"], "scan": [0.4], "track": [0.4]})
    m = pd.DataFrame({"latitude": [1.0], "longitude": [2.0], "brightness": [320.0], "acq_date": ["2021-08-01"],
                      "acq_time": [2130], "satellite": ["Terra"], "confidence": [20], "frp": [10.0],
                      "daynight": ["N"], "scan": [1.0], "track": [1.0]})
    a = firms._normalise(v, "VIIRS_SNPP_SP")
    b = firms._normalise(m, "MODIS_SP")
    assert a.confidence_class.iloc[0] == "high" and a.instrument.iloc[0] == "VIIRS"
    assert b.confidence_class.iloc[0] == "low" and b.instrument.iloc[0] == "MODIS"
    assert str(a.acq_datetime.iloc[0]) == "2021-08-01 09:45:00+00:00"


def test_cached_empty_window_reads_back(tmp_path, monkeypatch):
    monkeypatch.setattr(firms, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(firms, "_get", lambda url: "latitude,longitude")  # header only = no detections
    first = firms.area("k", "VIIRS_SNPP_SP", [0, 0, 1, 1], date(2021, 8, 1), 5)
    again = firms.area("k", "VIIRS_SNPP_SP", [0, 0, 1, 1], date(2021, 8, 1), 5)
    assert first.empty and again.empty and len(list(tmp_path.iterdir())) == 1
