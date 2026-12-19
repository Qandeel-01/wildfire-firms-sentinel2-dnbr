"""Run configuration: one YAML file per fire, plus secrets from the environment."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path

import yaml

REGIONS: dict[str, list[float]] = {
    # (west, south, east, north)
    "canada_boreal": [-125, 52, -114, 60],
    "west_us": [-124, 36, -118, 42],
    "siberia": [95, 58, 140, 70],
    "greece_med": [20, 37, 28, 41],
    "australia_se": [145, -38, 152, -32],
}


def _shift_year(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 29 Feb
        return d.replace(year=d.year + years, day=28)


def firms_key(required: bool = True) -> str | None:
    """Read the FIRMS MAP_KEY from the environment (or a .env file). Never hardcode it."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    key = os.environ.get("FIRMS_MAP_KEY", "").strip() or None
    if required and not key:
        raise RuntimeError(
            "FIRMS_MAP_KEY is not set. Get a free key at "
            "https://firms.modaps.eosdis.nasa.gov/api/map_key/ and put it in .env"
        )
    return key


@dataclass
class FireConfig:
    name: str
    bbox: list[float]  # analysis extent (west, south, east, north), EPSG:4326
    fire_start: str  # YYYY-MM-DD
    fire_end: str  # YYYY-MM-DD (containment / last detection)
    pre_window: str | None = None  # "YYYY-MM-DD/YYYY-MM-DD"; derived if None
    post_window: str | None = None
    assessment: str = "extended"  # "extended" (one year later, same season) or "initial"
    resolution: int = 20  # metres
    max_cloud: float = 40.0  # per-scene cloud cover filter (%)
    max_scenes: int = 3  # clearest N scenes per MGRS tile in each composite
    perimeter: str | None = None  # path/URL to reference perimeter, or "nifc"
    nifc_incident: str | None = None  # incident name for NIFC lookup
    nifc_year: int | None = None
    mtbs_severity: str | None = None  # optional MTBS dnbr6 GeoTIFF for severity validation
    firms_sources: list[str] = field(default_factory=lambda: ["VIIRS_SNPP", "VIIRS_NOAA20", "MODIS"])
    offset_correction: bool = True
    recovery_years: int = 0  # >0 runs post-fire recovery tracking
    drivers: bool = True  # land cover / terrain / weather analysis
    ml_baseline: bool = True  # random-forest comparison (needs a reference perimeter)
    output_dir: str = "outputs"

    @property
    def start(self) -> date:
        return date.fromisoformat(self.fire_start)

    @property
    def end(self) -> date:
        return date.fromisoformat(self.fire_end)

    def windows(self) -> tuple[str, str]:
        """Pre/post imagery windows.

        Pre: the 45 days before ignition.
        Post, ``assessment="extended"`` (default, as MTBS): the same calendar window one
        year later (or later, if the fire was still burning), so pre and post share
        phenology and sun angle.  ``"initial"``: 7-75 days after the fire ended.
        """
        pre_s, pre_e = self.start - timedelta(days=45), self.start - timedelta(days=1)
        pre = self.pre_window or f"{pre_s}/{pre_e}"
        if self.post_window:
            return pre, self.post_window
        if self.assessment == "initial":
            return pre, f"{self.end + timedelta(days=7)}/{self.end + timedelta(days=75)}"
        k = 1
        while _shift_year(pre_s, k) <= self.end:
            k += 1
        return pre, f"{_shift_year(pre_s, k)}/{_shift_year(pre_e, k)}"

    @property
    def out(self) -> Path:
        p = Path(self.output_dir) / self.slug
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def slug(self) -> str:
        return "".join(c if c.isalnum() else "_" for c in self.name.lower()).strip("_")

    @classmethod
    def from_yaml(cls, path: str | Path) -> FireConfig:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)
