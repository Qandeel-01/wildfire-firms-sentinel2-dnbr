"""Command line: ``wildfire run|detect|config|batch|alert``."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .config import REGIONS, FireConfig, firms_key


def _bbox(s: str) -> list[float]:
    if s in REGIONS:
        return REGIONS[s]
    vals = [float(v) for v in s.split(",")]
    if len(vals) != 4:
        raise argparse.ArgumentTypeError("bbox must be a region name or 'west,south,east,north'")
    return vals


def cmd_run(a):
    from .pipeline import run

    for path in a.configs:
        cfg = FireConfig.from_yaml(path)
        if a.resolution:
            cfg.resolution = a.resolution
        if a.output_dir:
            cfg.output_dir = a.output_dir
        run(cfg)


def cmd_detect(a):
    """Find fire events in a region / period and optionally write one config per event."""
    from . import events, firms

    key = firms_key()
    end = date.fromisoformat(a.end) if a.end else date.today()
    start = date.fromisoformat(a.start) if a.start else end - timedelta(days=a.days - 1)
    gdf = firms.fetch(key, a.bbox, start, end)
    evs = events.summarise(events.cluster(gdf, a.eps_km, a.eps_days), min_detections=a.min_detections)
    df = pd.DataFrame([e.__dict__ for e in evs])
    print(df.to_string(index=False) if len(df) else "no events")
    if a.write_configs and len(evs):
        Path(a.write_configs).mkdir(parents=True, exist_ok=True)
        for e in evs[: a.top]:
            cfg = FireConfig(name=f"event_{e.start}_{e.event_id}", bbox=e.bbox, fire_start=str(e.start),
                             fire_end=str(e.end))
            p = Path(a.write_configs) / f"{cfg.slug}.yaml"
            cfg.to_yaml(p)
            print("wrote", p)


def cmd_config(a):
    """Build a config from an NIFC incident (perimeter, dates and bbox filled automatically)."""
    from .perimeters import nifc_perimeter

    p = nifc_perimeter(a.incident, a.year, a.state)
    utm = p.estimate_utm_crs()
    w, s, e, n = p.to_crs(utm).buffer(a.buffer_km * 1000).to_crs(4326).total_bounds
    start = p["discovered"].iloc[0] if "discovered" in p and p["discovered"].iloc[0] else f"{a.year}-07-01"
    end = p["contained"].iloc[0] if "contained" in p and p["contained"].iloc[0] else f"{a.year}-10-31"
    cfg = FireConfig(name=f"{a.incident.title()} {a.year}", bbox=[round(float(v), 4) for v in (w, s, e, n)],
                     fire_start=str(start), fire_end=str(end), perimeter="nifc", nifc_incident=a.incident,
                     nifc_year=a.year)
    out = Path(a.out or f"configs/{cfg.slug}.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg.to_yaml(out)
    print(f"wrote {out}  ({float(p['gis_acres'].iloc[0]):,.0f} acres, {start} -> {end})")


def cmd_batch(a):
    """Run every NIFC fire >= min-acres for a year/state."""
    from .perimeters import nifc_large_fires
    from .pipeline import run

    cat = nifc_large_fires(a.year, a.min_acres, a.state)
    print(cat.drop(columns="bbox").to_string(index=False))
    if a.dry_run:
        return
    rows = []
    for r in cat.head(a.limit).itertuples():
        ns = argparse.Namespace(incident=r.incident, year=a.year, state=r.state, buffer_km=3,
                                out=f"configs/batch_{a.year}/{r.incident.lower().replace(' ', '_')}.yaml")
        try:
            cmd_config(ns)
            cfg = FireConfig.from_yaml(ns.out)
            cfg.resolution, cfg.output_dir = a.resolution, f"outputs/batch_{a.year}"
            s = run(cfg)
            v = s.get("validation_perimeter", {})
            rows.append({"incident": r.incident, "acres": r.acres, "burned_ha": s["severity"]["burned_low_or_higher_ha"],
                         "high_ha": s["severity"]["area_by_class_ha"].get("High"), "f1": v.get("f1"),
                         "iou": v.get("iou")})
        except Exception as e:  # noqa: BLE001
            print(f"!! {r.incident}: {e}", file=sys.stderr)
            rows.append({"incident": r.incident, "acres": r.acres, "error": str(e)})
    Path(f"outputs/batch_{a.year}").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"outputs/batch_{a.year}/batch_summary.csv", index=False)


def cmd_alert(a):
    from .alerts import check, notify

    hot, msg = check(firms_key(), a.bbox, a.days, a.frp)
    print(msg)
    if len(hot) and not a.dry_run:
        print("sent via:", notify(msg) or "no channel configured")
    if a.json:
        print(json.dumps({"n_high_frp": len(hot)}))


def main(argv=None):
    p = argparse.ArgumentParser(prog="wildfire", description=__doc__)
    sub = p.add_subparsers(required=True)

    r = sub.add_parser("run", help="run the full pipeline for one or more YAML configs")
    r.add_argument("configs", nargs="+")
    r.add_argument("--resolution", type=int)
    r.add_argument("--output-dir")
    r.set_defaults(func=cmd_run)

    d = sub.add_parser("detect", help="cluster FIRMS detections into fire events")
    d.add_argument("--bbox", type=_bbox, required=True, help=f"region name {list(REGIONS)} or w,s,e,n")
    d.add_argument("--start")
    d.add_argument("--end")
    d.add_argument("--days", type=int, default=10)
    d.add_argument("--eps-km", type=float, default=3.0)
    d.add_argument("--eps-days", type=float, default=3.0)
    d.add_argument("--min-detections", type=int, default=20)
    d.add_argument("--write-configs", metavar="DIR")
    d.add_argument("--top", type=int, default=5)
    d.set_defaults(func=cmd_detect)

    c = sub.add_parser("config", help="make a config from an NIFC incident name")
    c.add_argument("incident")
    c.add_argument("year", type=int)
    c.add_argument("--state", help="two-letter US state, e.g. CA")
    c.add_argument("--buffer-km", type=float, default=3)
    c.add_argument("--out")
    c.set_defaults(func=cmd_config)

    b = sub.add_parser("batch", help="run all large NIFC fires of a year")
    b.add_argument("year", type=int)
    b.add_argument("--state")
    b.add_argument("--min-acres", type=float, default=100_000)
    b.add_argument("--limit", type=int, default=10)
    b.add_argument("--resolution", type=int, default=60)
    b.add_argument("--dry-run", action="store_true")
    b.set_defaults(func=cmd_batch)

    al = sub.add_parser("alert", help="check recent high-FRP detections and notify")
    al.add_argument("--bbox", type=_bbox, required=True)
    al.add_argument("--days", type=int, default=1)
    al.add_argument("--frp", type=float, default=100)
    al.add_argument("--dry-run", action="store_true")
    al.add_argument("--json", action="store_true")
    al.set_defaults(func=cmd_alert)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
