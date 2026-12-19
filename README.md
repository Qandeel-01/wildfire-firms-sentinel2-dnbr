# Wildfire Detection and Burn Severity Mapping: FIRMS + Sentinel-2 dNBR

A Python package and CLI that turns NASA FIRMS active-fire detections and Sentinel-2 imagery into
validated burn-severity maps, fire-progression perimeters and driver analyses. It works for one fire or
a whole season.

```
FIRMS archive/NRT ─► fire-event clustering ─► daily progression perimeters
        │                                                  │
Sentinel-2 L2A (cloud-masked median composites) ─► NBR ─► dNBR (offset-corrected) / RBR / RdNBR
        │                                                  │
NIFC perimeter ─► area inside perimeter, validation (F1 / IoU / kappa), MTBS confusion matrix
        │
WorldCover · Copernicus DEM · Open-Meteo ─► severity drivers   |   random forest vs threshold   |   recovery
        ▼
COG GeoTIFFs · GeoJSON · CSV · figures · REPORT.md ─► Streamlit dashboard / TiTiler tiles / alerts
```

**Case study:** Dixie Fire, California (2021), 963,309 acres (389,838 ha), at the time the largest
single wildfire in California history.

---

## Quick start

```bash
git clone https://github.com/Qandeel-01/wildfire-firms-sentinel2-dnbr && cd wildfire-firms-sentinel2-dnbr
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[app,dev]"
cp .env.example .env                              # add your free FIRMS_MAP_KEY

wildfire run configs/dixie_2021.yaml              # full pipeline -> outputs/dixie_2021/
streamlit run app/streamlit_app.py                # browse results
```

Get a FIRMS key at <https://firms.modaps.eosdis.nasa.gov/api/map_key/>. Imagery comes from Microsoft
Planetary Computer and needs no account.

## Commands

| Command | What it does |
|---|---|
| `wildfire config "Caldor" 2021 --state CA` | Builds a config from the NIFC perimeter (bbox, start/end dates filled in automatically) |
| `wildfire run configs/<fire>.yaml [--resolution 30]` | Full pipeline for one or more fires |
| `wildfire detect --bbox west_us --start 2021-07-01 --end 2021-08-31 --write-configs configs/auto` | Clusters FIRMS detections into fire events and writes a config for each |
| `wildfire batch 2021 --state CA --min-acres 100000` | Runs every large NIFC fire of a year and writes `batch_summary.csv` |
| `wildfire alert --bbox greece_med --frp 100` | Checks the last 24 h for high-FRP detections and notifies via Telegram/e-mail |

## Method

| Step | Detail |
|---|---|
| Active fire | FIRMS VIIRS S-NPP, VIIRS NOAA-20 and MODIS. Uses the **standard-processing archive** when available, else NRT, in 5-day API chunks with on-disk caching. Low-confidence detections are dropped. |
| Fire events | Spatio-temporal DBSCAN (about 3 km / 3 days) in UTM. Keeps the events touching the reference perimeter. |
| Progression | Cumulative concave hull of the detections plus their sensor footprints (VIIRS 375 m, MODIS 1 km) for each day. Reports daily growth (ha) and spread (km/day). |
| Imagery | Sentinel-2 L2A, clearest *N* scenes **per MGRS tile** so the whole fire is covered. Masked with SCL (cloud, shadow, cirrus, snow) and combined as a median composite. Handles the processing-baseline ≥ 04.00 `BOA_ADD_OFFSET` for 2022+ scenes. |
| Assessment | **Extended** by default (as MTBS): pre = 45 days before ignition; post = the same calendar window one year later, so phenology and sun angle match. `assessment: initial` uses 7 to 75 days after containment. |
| Indices | NBR (B8A, B12); dNBR minus the **offset** (median dNBR in an unburned 0.5 to 3 km ring outside the perimeter, Miller & Thode 2007); RBR (Parks et al. 2014); RdNBR. |
| Classes | Key & Benson (2006), including enhanced regrowth: < −0.251, −0.251 to −0.101, −0.1 to 0.1 unburned, 0.1 low, 0.27 moderate-low, 0.44 moderate-high, ≥ 0.66 high. |
| Areas | Computed **inside the NIFC perimeter** from pixel area in UTM. Whole-extent areas are also reported in `summary.json`. |
| Validation | Pixel agreement of the burned mask (≥ Low) with the NIFC perimeter: precision, recall, F1, IoU, kappa. Optional confusion matrix against an MTBS `dnbr6` raster (`mtbs_severity:` in the config). |
| Drivers | ESA WorldCover (pre-fire year), Copernicus GLO-30 slope/aspect/elevation, and Open-Meteo (ERA5) daily temperature, RH, wind, gusts, VPD and precipitation correlated with daily growth. |
| ML baseline | Random forest on 10 spectral and index features vs the dNBR ≥ 0.1 threshold, scored on a **spatial checkerboard hold-out** (2 km blocks). |
| Recovery | `recovery_years: N` builds same-season NBR composites for each year after the fire, reported per severity class. |

<!-- RESULTS -->

## Outputs (`outputs/<fire>/`)

| File | Content |
|---|---|
| `dnbr.tif`, `rbr.tif`, `rdnbr.tif`, `severity_class.tif` | Cloud-optimised GeoTIFFs (UTM) |
| `firms_detections.geojson`, `daily_progression.geojson`, `fire_events.csv` | Active-fire products |
| `burned_area_dnbr.geojson`, `reference_perimeter.geojson` | Mapped burned area and the NIFC perimeter |
| `area_by_class.csv`, `severity_by_*.csv`, `weather_*.csv`, `ml_vs_threshold.csv`, `recovery.csv` | Tables |
| `figures/*.png`, `REPORT.md`, `summary.json` | Figures, readable report, machine-readable summary |

## Serving and automation

- **Dashboard:** `streamlit run app/streamlit_app.py` shows a map of the progression, burned area and perimeter, plus figures, tables and downloads.
- **Map tiles:** `docker compose up titiler` serves the COGs as XYZ tiles at <http://localhost:8000/cog/viewer>.
- **Alerts:** `.github/workflows/fire-alerts.yml` runs every 6 h. It needs the secrets `FIRMS_MAP_KEY` plus Telegram or SMTP details, and the repository variable `ALERT_BBOX`.
- **CI:** ruff and pytest (offline, synthetic data) on every push and PR.

## Repository layout

```
wildfire/            package: firms, events, perimeters, stac, severity, validate, drivers, ml, recovery, plots, pipeline, cli
configs/             one YAML per fire
app/                 Streamlit dashboard
tests/               offline unit tests (synthetic rasters / detections)
wildfire-firms.ipynb step-by-step walkthrough using the package
images/              README figures
```

## References

- Key, C. H. & Benson, N. C. (2006). *Landscape Assessment (LA): Sampling and analysis methods.* USDA RMRS-GTR-164-CD.
- Miller, J. D. & Thode, A. E. (2007). Quantifying burn severity in a heterogeneous landscape with a relative version of the delta Normalized Burn Ratio (dNBR). *Remote Sensing of Environment* 109, 66–80.
- Parks, S. A., Dillon, G. K. & Miller, C. (2014). A new metric for quantifying burn severity: the relativized burn ratio. *Remote Sensing* 6, 1827–1844.
- Schroeder, W. et al. (2014). The New VIIRS 375 m active fire detection data product. *Remote Sensing of Environment* 143, 85–96.
