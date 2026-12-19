"""Browse pipeline outputs: ``streamlit run app/streamlit_app.py``.

Reads every ``outputs/**/summary.json`` produced by ``wildfire run``.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parents[1] / "outputs"
st.set_page_config(page_title="Wildfire burn severity", layout="wide")


@st.cache_data
def runs() -> dict[str, Path]:
    return {json.loads(p.read_text(encoding="utf-8"))["name"] + f"  ({p.parent.relative_to(ROOT)})": p.parent
            for p in sorted(ROOT.glob("**/summary.json"))}


def layer(path: Path, color, line=False, opacity=0.35):
    if not path.exists():
        return None
    gdf = gpd.read_file(path).to_crs(4326)
    for c in gdf.columns:
        if c != "geometry" and not pd.api.types.is_numeric_dtype(gdf[c]):
            gdf[c] = gdf[c].astype(str)
    return pdk.Layer("GeoJsonLayer", json.loads(gdf.to_json()), stroked=True, filled=not line,
                     get_fill_color=color, get_line_color=color[:3] + [255], line_width_min_pixels=1.5,
                     opacity=opacity, pickable=True)


available = runs()
if not available:
    st.info(f"No runs found in {ROOT}. Run `wildfire run configs/dixie_2021.yaml` first.")
    st.stop()

choice = st.sidebar.selectbox("Fire", list(available))
out = available[choice]
s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
st.title(s["name"])
st.caption(f"Pre-fire `{s['windows']['pre']}`  |  post-fire `{s['windows']['post']}`  |  "
           f"{s['imagery']['resolution_m']} m  |  dNBR offset {s['severity']['dnbr_offset']:+.4f}")

sev = s["severity"]["area_by_class_ha"]
c = st.columns(5)
c[0].metric("Burned (>= Low)", f"{s['severity']['burned_low_or_higher_ha']:,.0f} ha")
c[1].metric("High severity", f"{sev.get('High', 0):,.0f} ha")
if "validation_perimeter" in s:
    v = s["validation_perimeter"]
    c[2].metric("Reference perimeter", f"{v['reference_perimeter_ha']:,.0f} ha")
    c[3].metric("F1 vs NIFC", f"{v['f1']:.3f}")
    c[4].metric("IoU vs NIFC", f"{v['iou']:.3f}")
if "firms" in s:
    st.sidebar.metric("FIRMS detections", f"{s['firms']['detections_this_fire']:,}")
    st.sidebar.write(f"{s['firms']['first']} to {s['firms']['last']}")

tab_map, tab_fig, tab_tables, tab_raw = st.tabs(["Map", "Figures", "Tables", "summary.json"])

with tab_map:
    layers = [lyr for lyr in (
        layer(out / "daily_progression.geojson", [255, 140, 0, 60]),
        layer(out / "burned_area_dnbr.geojson", [165, 0, 38, 140]),
        layer(out / "reference_perimeter.geojson", [0, 0, 0, 255], line=True, opacity=1),
    ) if lyr is not None]
    pts = out / "firms_detections.geojson"
    if pts.exists():
        f = gpd.read_file(pts)
        layers.append(pdk.Layer("ScatterplotLayer", f[["longitude", "latitude", "frp"]], get_position=["longitude", "latitude"],
                                get_radius=180, get_fill_color=[255, 255, 0, 120]))
    perim = out / "reference_perimeter.geojson"
    ref = gpd.read_file(perim if perim.exists() else out / "burned_area_dnbr.geojson").to_crs(4326)
    lon, lat = ref.union_all().centroid.coords[0]
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(longitude=lon, latitude=lat, zoom=8.5),
                             map_style=None, tooltip={"text": "{date}{area_ha}"}))
    st.caption("Orange = daily progression from FIRMS, red = dNBR burned area, black = NIFC perimeter, "
               "yellow = detections")

with tab_fig:
    figs = sorted((out / "figures").glob("*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, p in zip(cols, figs[i:i + 2], strict=False):
            col.image(str(p), caption=p.stem, width="stretch")

with tab_tables:
    for name in ["area_by_class", "severity_by_landcover", "severity_by_slope", "severity_by_aspect",
                 "weather_vs_growth", "ml_vs_threshold", "recovery", "fire_events"]:
        p = out / f"{name}.csv"
        if p.exists():
            st.subheader(name.replace("_", " ").capitalize())
            st.dataframe(pd.read_csv(p), width="stretch")
    for tif in sorted(out.glob("*.tif")):
        st.download_button(f"Download {tif.name}", tif.read_bytes(), file_name=tif.name)

with tab_raw:
    st.json(s)
