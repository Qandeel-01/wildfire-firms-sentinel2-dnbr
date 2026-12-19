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

## Results at a glance

<table>
  <tr>
    <td width="50%"><img src="images/03_severity_map.jpg" alt="Dixie Fire burn severity map from Sentinel-2 dNBR, NIFC perimeter in black"></td>
    <td width="50%"><img src="images/07_progression.jpg" alt="Dixie Fire daily progression from FIRMS detections, coloured by date"></td>
  </tr>
  <tr>
    <td align="center"><b>Burn severity</b> (Sentinel-2 dNBR, 20 m)<br>326,985 ha burned inside the NIFC perimeter, 68,765 ha high severity</td>
    <td align="center"><b>Fire progression</b> (133,014 FIRMS detections)<br>Largest single-day growth ≈ 59,000 ha, 5 Aug 2021</td>
  </tr>
  <tr>
    <td width="50%"><img src="images/04_rbr.jpg" alt="Relativized Burn Ratio map of the Dixie Fire"></td>
    <td width="50%"><img src="images/09_recovery.png" alt="Median NBR per severity class for three years after the fire"></td>
  </tr>
  <tr>
    <td align="center"><b>Relativized Burn Ratio</b><br>Severity normalised by pre-fire vegetation</td>
    <td align="center"><b>Recovery</b> (2022 to 2025)<br>High severity regains 60% of lost NBR by year 3</td>
  </tr>
</table>

| Metric | Value |
|---|---|
| Burned (Low or higher) inside the perimeter | **326,985 ha** (83.6% of the perimeter) |
| High severity | **68,765 ha** (17.6%); 20% of tree cover vs 1.3% of grassland |
| Agreement with the NIFC perimeter | precision **0.878**, recall **0.836**, F1 **0.857** |
| Random forest vs dNBR threshold | F1 **0.877** vs 0.857 (spatial hold-out, 15.7 M pixels) |
| Strongest weather link to daily growth | vapour-pressure deficit, Spearman ρ = **+0.61** |

Full figures and tables: [Results](#results-dixie-fire-2021-20-m-extended-assessment).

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

## Results: Dixie Fire 2021 (20 m, extended assessment)

Reproduce with `wildfire run configs/dixie_2021.yaml`. The first run takes about 1 h (Sentinel-2 composites, then 3 years of recovery); reruns use the composite cache.

![Dashboard](images/00_dashboard.jpg)

### Burn severity

![Burn severity map](images/03_severity_map.jpg)

> Offset-corrected dNBR (offset −0.014), from pre-fire (30 May to 13 Jul 2021) and post-fire (30 May to 13 Jul 2022) median composites of 33 scenes each, 99.8% / 100% valid. Open water (NDWI > 0, 29,000 ha) and pre-fire non-vegetated land (NDVI < 0.15, 90,300 ha) are masked in white. Without the masks, Honey Lake (east), which dried from shallow water into a bright playa, was mapped as "high severity".

**Area by class inside the NIFC perimeter:**

| Class | Area (ha) | % |
|---|---:|---:|
| Enhanced regrowth | 3,429 | 0.9 |
| Unburned | 60,604 | 15.5 |
| Low | 91,866 | 23.5 |
| Moderate-low | 78,810 | 20.2 |
| Moderate-high | 87,543 | 22.4 |
| **High** | **68,765** | **17.6** |
| **Burned (Low or higher)** | **326,985** | **83.6** |

<table>
  <tr>
    <td width="50%"><img src="images/06_area_by_class.png" alt="Bar chart of area by severity class inside the perimeter"></td>
    <td width="50%"><img src="images/05_dnbr_histogram.png" alt="Histogram of dNBR inside the perimeter with class thresholds"></td>
  </tr>
  <tr>
    <td align="center">Area by severity class inside the perimeter</td>
    <td align="center">dNBR distribution inside the perimeter (dashed lines = class thresholds)</td>
  </tr>
</table>

![Relativized Burn Ratio](images/04_rbr.jpg)

> RBR (Parks et al. 2014) divides dNBR by pre-fire NBR + 1.001, so severity is comparable across vegetation types. The burn scar at the bottom-right, outside the perimeter, is the neighbouring Sugar Fire.

Severity strongly follows fuel type. Tree cover makes up 87% of the area inside the perimeter (mean dNBR 0.42, **20% high severity**). Grassland has a mean dNBR of 0.13 and only 1.3% high severity.

### Validation

| Check | Result |
|---|---|
| Burned mask vs NIFC perimeter (pixel level) | precision **0.878**, recall **0.836**, F1 **0.857**, IoU 0.749, kappa 0.794 |
| Random forest vs dNBR ≥ 0.1 (15.7 M held-out pixels, 2 km spatial blocks) | F1 **0.877** vs 0.857 (recall 0.880 vs 0.837 at equal precision). RBR (0.31), dNBR (0.24) and RdNBR (0.21) are the most important features |
| Perimeter area | Polygon 402,054 ha (NIFC reports 389,838 ha). Recall below 1 is expected: the perimeter includes unburned islands |

### Fire progression and weather

![Daily detections](images/01_daily_detections.png)

![Fire progression](images/07_progression.jpg)

> 133,014 VIIRS and MODIS detections (14 Jul to 17 Oct) clustered into the Dixie event. A neighbouring fire already burning before ignition (the Sugar Fire, discovered 2 Jul) is excluded automatically. The largest single-day growth was about 59,000 ha on 5 Aug 2021 (UTC). That run destroyed Greenville on the evening of 4 Aug, local time.

![Growth vs weather](images/08_growth_weather.png)

Daily growth is driven by atmospheric dryness. Spearman ρ with daily growth: VPD **+0.61**, max temperature +0.59, minimum RH **−0.57**, precipitation −0.25, max wind +0.16.

### Recovery

![Recovery](images/09_recovery.png)

| Share of lost NBR regained | Year 1 | Year 2 | Year 3 |
|---|---:|---:|---:|
| High | 18% | 44% | 60% |
| Moderate-high | 17% | 38% | 53% |
| Moderate-low | 13% | 22% | 37% |
| Low | 15% | 7% | 20% |

High-severity areas recover the most in relative terms. Shrubs and herbs resprout quickly where the conifer canopy was removed, which raises NBR without the forest coming back.

### Before / after

![Before and after](images/02_before_after.jpg)

---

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
