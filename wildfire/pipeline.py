"""End-to-end run for one fire: FIRMS -> events -> progression -> Sentinel-2 composites ->
dNBR/RBR/RdNBR -> severity + areas -> validation -> drivers -> ML -> recovery -> outputs."""

from __future__ import annotations

import json
import time
import traceback
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import events, firms, perimeters, plots, severity, stac, validate
from .config import FireConfig, firms_key


class Log:
    def __init__(self):
        self.t0 = time.time()
        self.warnings: list[str] = []

    def __call__(self, msg: str):
        print(f"[{time.time() - self.t0:7.1f}s] {msg}", flush=True)

    def warn(self, step: str, err: Exception):
        msg = f"{step} skipped: {type(err).__name__}: {err}"
        self.warnings.append(msg)
        self(f"WARNING {msg}")
        traceback.print_exc()


def _write_cog(da, path: Path, nodata=None):
    da = da.astype("float32") if da.dtype.kind == "f" else da
    if nodata is not None:
        da = da.rio.write_nodata(nodata)
    da.rio.to_raster(path, driver="COG", compress="DEFLATE")


def _df_md(df: pd.DataFrame, index=True) -> str:
    """Tiny markdown table writer (avoids the optional tabulate dependency)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        cells = [f"{v:,.2f}" if isinstance(v, float | np.floating) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run(cfg: FireConfig) -> dict:
    log = Log()
    out = cfg.out
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    summary: dict = {"name": cfg.name, "config": cfg.__dict__.copy()}

    # 1. reference perimeter --------------------------------------------------------------
    perim = None
    ref_acres = None
    if cfg.perimeter:
        try:
            perim = perimeters.load_perimeter(cfg.perimeter, cfg.nifc_incident, cfg.nifc_year)
            ref_acres = float(perim["gis_acres"].iloc[0]) if "gis_acres" in perim else None
            perim.to_file(out / "reference_perimeter.geojson", driver="GeoJSON")
            log(f"reference perimeter loaded ({ref_acres or 0:,.0f} acres)")
        except Exception as e:  # noqa: BLE001
            log.warn("reference perimeter", e)
    pre_w, post_w = cfg.windows()
    summary["windows"] = {"pre": pre_w, "post": post_w}

    # 2. FIRMS detections + event clustering + progression ---------------------------------
    fires = prog = None
    key = firms_key(required=False)
    if key:
        try:
            log("downloading FIRMS detections")
            raw = firms.fetch(key, cfg.bbox, cfg.start - timedelta(days=2), cfg.end, cfg.firms_sources)
            clustered = events.cluster(raw)
            evs = events.summarise(clustered)
            pd.DataFrame([e.__dict__ for e in evs]).to_csv(out / "fire_events.csv", index=False)
            if perim is not None:  # keep detections of the event(s) overlapping the perimeter
                near = perim.to_crs(clustered.estimate_utm_crs()).buffer(3000).to_crs(4326).union_all()
                # keep events with most of their detections inside the perimeter: drops
                # neighbouring fires whose clusters merely touch it
                # and that ignited no earlier than the configured start (pre-existing fires)
                stats = clustered.assign(inside=clustered.intersects(near)).groupby("event_id").agg(
                    frac=("inside", "mean"), first=("acq_date", "min"))
                keep = (stats.frac >= 0.5) & (stats["first"].dt.date >= cfg.start - timedelta(days=1))
                ids = set(stats[keep].index) - {-1}
                fires = clustered[clustered.event_id.isin(ids)]
            elif evs:
                fires = clustered[clustered.event_id == evs[0].event_id]
            else:
                fires = clustered
            fires.to_file(out / "firms_detections.geojson", driver="GeoJSON")
            prog = perimeters.daily_progression(fires)
            prog.assign(date=prog["date"].astype(str)).to_file(out / "daily_progression.geojson", driver="GeoJSON")
            summary["firms"] = {"detections_in_bbox": len(raw), "detections_this_fire": len(fires),
                                "events_in_bbox": len(evs),
                                "by_satellite": fires.groupby("satellite").size().to_dict(),
                                "first": str(fires.acq_date.min().date()), "last": str(fires.acq_date.max().date()),
                                "hotspot_area_ha": float(prog.area_ha.iloc[-1]),
                                "max_daily_growth_ha": float(prog.growth_ha.max()),
                                "max_growth_date": str(prog.loc[prog.growth_ha.idxmax(), "date"])}
            plots.daily_detections(fires, f"{cfg.name}: daily FIRMS detections by satellite",
                                   figs / "01_daily_detections.png")
            log(f"FIRMS: {len(fires)} detections for this fire, {len(evs)} events in bbox")
        except Exception as e:  # noqa: BLE001
            log.warn("FIRMS", e)
    else:
        log.warn("FIRMS", RuntimeError("FIRMS_MAP_KEY not set"))

    # 3. Sentinel-2 composites --------------------------------------------------------------
    log(f"searching Sentinel-2: pre {pre_w}, post {post_w}")
    cat = stac.catalog()
    epsg = stac.utm_epsg(cfg.bbox)
    pre_items = stac.search(cfg.bbox, pre_w, cfg.max_cloud, cfg.max_scenes, cat)
    post_items = stac.search(cfg.bbox, post_w, cfg.max_cloud, cfg.max_scenes, cat)
    log(f"compositing {len(pre_items)} pre + {len(post_items)} post scenes at {cfg.resolution} m (EPSG:{epsg})")
    pre = stac.cached_composite(pre_items, cfg.bbox, cfg.resolution, epsg)
    post = stac.cached_composite(post_items, cfg.bbox, cfg.resolution, epsg)
    valid_pre, valid_post = stac.check_valid(pre, "pre-fire"), stac.check_valid(post, "post-fire")
    log(f"composites valid: pre {valid_pre:.1%}, post {valid_post:.1%}")
    summary["imagery"] = {"pre_scenes": [i.id for i in pre_items], "post_scenes": [i.id for i in post_items],
                          "epsg": epsg, "resolution_m": cfg.resolution, "shape": list(pre["B8A"].shape),
                          "valid_fraction": {"pre": valid_pre, "post": valid_post}}

    # 4. severity -----------------------------------------------------------------------------
    px_ha = cfg.resolution**2 / 1e4
    water = severity.water_mask(pre, post)
    bare = severity.nonvegetated_mask(pre) & ~water
    masked = water | bare
    nbr_pre, nbr_post = severity.nbr(pre).where(~masked), severity.nbr(post).where(~masked)
    water_ha, bare_ha = float(water.sum()) * px_ha, float(bare.sum()) * px_ha
    log(f"masked {water_ha:,.0f} ha open water (NDWI > 0) and {bare_ha:,.0f} ha non-vegetated "
        "(pre-fire NDVI < 0.15)")
    raw_dnbr = nbr_pre - nbr_post
    off = severity.offset(raw_dnbr, perim) if cfg.offset_correction else 0.0
    idx = severity.indices(nbr_pre, nbr_post, off)
    for v in idx.data_vars:
        idx[v] = idx[v].rio.write_crs(f"EPSG:{epsg}")
    classes = severity.classify(idx.dnbr)
    inside = severity.perimeter_mask(idx.dnbr, perim) if perim is not None else None
    table_in = severity.area_table(classes, inside)
    table_all = severity.area_table(classes)
    table_in.to_csv(out / "area_by_class.csv", index=False)
    burned_ha = float(table_in[table_in["class"].isin([severity.CLASS_NAMES[i] for i in severity.BURNED_CLASSES])]
                      .area_ha.sum())
    summary["severity"] = {"dnbr_offset": off, "water_masked_ha": water_ha, "nonvegetated_masked_ha": bare_ha, "scope": "inside reference perimeter" if inside is not None
                           else "whole analysis extent",
                           "area_by_class_ha": dict(zip(table_in["class"], table_in.area_ha.round(1), strict=True)),
                           "burned_low_or_higher_ha": burned_ha,
                           "area_whole_extent_ha": dict(zip(table_all["class"], table_all.area_ha.round(1),
                                                            strict=True))}
    log(f"dNBR offset {off:+.4f}; burned (>= Low) {burned_ha:,.0f} ha")

    _write_cog(idx.dnbr, out / "dnbr.tif")
    _write_cog(idx.rbr, out / "rbr.tif")
    _write_cog(idx.rdnbr, out / "rdnbr.tif")
    _write_cog(classes, out / "severity_class.tif", nodata=255)

    # 5. dNBR-derived burned polygons + validation -----------------------------------------------
    try:
        polys = perimeters.burned_polygons(idx.dnbr, 0.1, hotspots=fires)
        polys.to_crs(4326).to_file(out / "burned_area_dnbr.geojson", driver="GeoJSON")
        summary["burned_polygons"] = {"n": len(polys), "area_ha": float(polys.area_ha.sum())}
    except Exception as e:  # noqa: BLE001
        log.warn("burned polygons", e)
    if perim is not None:
        try:
            burned = classes.isin(severity.BURNED_CLASSES).where(classes != 255)
            summary["validation_perimeter"] = validate.burned_area_accuracy(burned, perim, ref_acres)
            v = summary["validation_perimeter"]
            log(f"vs NIFC: F1 {v['f1']:.3f}, IoU {v['iou']:.3f}, precision {v['precision']:.3f}, "
                f"recall {v['recall']:.3f}")
        except Exception as e:  # noqa: BLE001
            log.warn("perimeter validation", e)
    if cfg.mtbs_severity:
        try:
            cm, stats = validate.severity_vs_mtbs(classes, cfg.mtbs_severity)
            cm.to_csv(out / "confusion_vs_mtbs.csv")
            summary["validation_mtbs"] = stats
        except Exception as e:  # noqa: BLE001
            log.warn("MTBS validation", e)

    # 6. drivers ---------------------------------------------------------------------------------
    wx = None
    if cfg.drivers:
        from . import drivers

        within = inside if inside is not None else classes != 255
        try:
            lc = drivers.landcover(idx.dnbr, cfg.start.year)
            t = drivers.severity_by_landcover(idx.dnbr, classes, lc, within)
            t.to_csv(out / "severity_by_landcover.csv")
            summary["landcover"] = t[["total_ha", "mean_dnbr", "pct_high"]].round(2).to_dict("index")
            log("land cover analysis done")
        except Exception as e:  # noqa: BLE001
            log.warn("land cover", e)
        try:
            terr = drivers.terrain(idx.dnbr)
            tt = drivers.severity_by_terrain(idx.dnbr, terr, within)
            for k, df in tt.items():
                df.to_csv(out / f"severity_by_{k}.csv")
            summary["terrain_spearman"] = tt["spearman"]["dnbr"].round(3).to_dict()
            log("terrain analysis done")
        except Exception as e:  # noqa: BLE001
            log.warn("terrain", e)
        try:
            lon, lat = (perim.union_all().centroid.coords[0] if perim is not None
                        else ((cfg.bbox[0] + cfg.bbox[2]) / 2, (cfg.bbox[1] + cfg.bbox[3]) / 2))
            wx = drivers.weather(lon, lat, cfg.start - timedelta(days=7), min(cfg.end, date.today()))
            wx.to_csv(out / "weather_daily.csv", index=False)
            if prog is not None:
                corr = drivers.weather_vs_growth(wx, prog)
                corr.to_csv(out / "weather_vs_growth.csv")
                summary["weather_vs_growth_spearman"] = corr.to_dict()
            log("weather analysis done")
        except Exception as e:  # noqa: BLE001
            log.warn("weather", e)

    # 7. ML baseline ------------------------------------------------------------------------------
    if cfg.ml_baseline and inside is not None:
        try:
            from . import ml

            stack = ml.feature_stack(idx, pre, post)
            res, _ = ml.compare(stack, inside, cfg.resolution)
            res.to_csv(out / "ml_vs_threshold.csv", index=False)
            summary["ml_vs_threshold"] = res.to_dict("records")
            summary["ml_feature_importance"] = res.attrs["importance"]
            log("ML comparison:\n" + res.to_string(index=False))
        except Exception as e:  # noqa: BLE001
            log.warn("ML baseline", e)

    # 8. recovery ---------------------------------------------------------------------------------
    rec = None
    if cfg.recovery_years > 0:
        try:
            from . import recovery

            within = inside if inside is not None else classes != 255
            rec = recovery.track(nbr_pre, classes, within, post_w, cfg.recovery_years, cfg.bbox, cfg.max_cloud)
            rec.to_csv(out / "recovery.csv", index=False)
            summary["recovery"] = rec.round(3).to_dict("records")
            log("recovery tracking done")
        except Exception as e:  # noqa: BLE001
            log.warn("recovery", e)

    # 9. figures ----------------------------------------------------------------------------------
    log("rendering figures")
    yr = cfg.start.year
    try:
        plots.before_after(pre, post, (f"pre-fire ({pre_w})", f"post-fire ({post_w})"),
                           figs / "02_before_after.png")
        plots.severity_map(classes, perim, f"{cfg.name}: burn severity (Sentinel-2 dNBR)", figs / "03_severity_map.png")
        plots.continuous_map(idx.rbr, perim, f"{cfg.name}: Relativized Burn Ratio", "RBR",
                             path=figs / "04_rbr.png")
        plots.histogram(idx.dnbr, inside, f"{cfg.name}: dNBR distribution inside perimeter "
                        "(dashed = class thresholds)", figs / "05_dnbr_histogram.png")
        plots.area_bars(table_in, f"{cfg.name}: area by severity class", figs / "06_area_by_class.png")
        if prog is not None:
            plots.progression(prog, fires, post, perim, f"{cfg.name}: fire progression ({yr})",
                              figs / "07_progression.png")
            plots.growth(prog, wx, f"{cfg.name}: daily growth vs fire weather", figs / "08_growth_weather.png")
            plots.dashboard(post, classes, table_in, prog, perim, f"{cfg.name} - wildfire tracking & burn severity",
                            figs / "00_dashboard.png")
        if rec is not None and len(rec):
            plots.recovery_curve(rec, f"{cfg.name}: post-fire NBR recovery by severity", figs / "09_recovery.png")
    except Exception as e:  # noqa: BLE001
        log.warn("figures", e)

    summary["warnings"] = log.warnings
    summary["runtime_s"] = round(time.time() - log.t0, 1)
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    _report(cfg, summary, table_in, out)
    log(f"done -> {out}")
    return summary


def _report(cfg: FireConfig, s: dict, table: pd.DataFrame, out: Path) -> None:
    L = [f"# {cfg.name} - burn severity report", "",
         f"Pre-fire window: `{s['windows']['pre']}`  |  Post-fire window: `{s['windows']['post']}`  |  "
         f"Resolution: {cfg.resolution} m  |  dNBR offset: {s['severity']['dnbr_offset']:+.4f}", "",
         f"## Area by severity ({s['severity']['scope']})", "",
         _df_md(table[["class", "area_ha", "percent"]], index=False), ""]
    if "validation_perimeter" in s:
        v = s["validation_perimeter"]
        L += ["## Validation against NIFC perimeter", "",
              f"- Precision {v['precision']:.3f}, recall {v['recall']:.3f}, F1 {v['f1']:.3f}, IoU {v['iou']:.3f}, "
              f"kappa {v['kappa']:.3f}",
              f"- Mapped burned (>= Low) inside perimeter: {v['mapped_burned_inside_perimeter_ha']:,.0f} ha; "
              f"perimeter polygon area: {v['reference_perimeter_ha']:,.0f} ha"
              + (f" (NIFC reported: {v['reference_reported_ha']:,.0f} ha)" if "reference_reported_ha" in v else ""),
              f"- Mapped burned (>= Low) anywhere in the extent: {v['mapped_burned_ha']:,.0f} ha", ""]
    if "firms" in s:
        f = s["firms"]
        L += ["## Active fire (FIRMS)", "",
              f"- {f['detections_this_fire']:,} detections ({f['first']} to {f['last']}), "
              f"hotspot-derived area {f['hotspot_area_ha']:,.0f} ha (upper bound: sensor footprints)",
              f"- Largest daily growth: {f['max_daily_growth_ha']:,.0f} ha on {f['max_growth_date']}", ""]
    if "ml_vs_threshold" in s:
        L += ["## Random forest vs dNBR threshold (spatial block hold-out)", "",
              _df_md(pd.DataFrame(s["ml_vs_threshold"]), index=False), ""]
    if s.get("warnings"):
        L += ["## Warnings", ""] + [f"- {w}" for w in s["warnings"]] + [""]
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
