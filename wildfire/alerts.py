"""High-intensity fire alerts from near-real-time FIRMS data (Telegram and/or e-mail)."""

from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage

import geopandas as gpd
import requests

from . import events, firms


def check(key: str, bbox: list[float], days: int = 1, frp_threshold: float = 100.0) -> tuple[gpd.GeoDataFrame, str]:
    gdf = firms.recent(key, bbox, days, ["VIIRS_SNPP", "VIIRS_NOAA20", "VIIRS_NOAA21", "MODIS"])
    if gdf.empty:
        return gdf, f"No detections in the last {days} day(s)."
    hot = gdf[gdf.frp >= frp_threshold]
    if hot.empty:
        return hot, f"{len(gdf)} detections, none >= {frp_threshold:g} MW."
    evs = events.summarise(events.cluster(gdf, min_samples=3), min_detections=3)
    lines = [f"FIRE ALERT: {len(hot)} detections >= {frp_threshold:g} MW in the last {days} day(s) "
             f"(bbox {bbox}).", f"{len(evs)} active fire cluster(s):"]
    for e in sorted(evs, key=lambda ev: ev.max_frp, reverse=True)[:10]:
        lines.append(f"- {e.n_detections} det., max FRP {e.max_frp:.0f} MW at "
                     f"{e.centroid[1]:.3f}, {e.centroid[0]:.3f} "
                     f"(https://firms.modaps.eosdis.nasa.gov/map/#d:24hrs;@{e.centroid[0]:.3f},{e.centroid[1]:.3f},9z)")
    return hot, "\n".join(lines)


def notify(message: str) -> list[str]:
    """Send via every configured channel. Returns the channels used."""
    sent = []
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if token and chat:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat, "text": message, "disable_web_page_preview": True}, timeout=30)
        r.raise_for_status()
        sent.append("telegram")
    host, to = os.environ.get("SMTP_HOST"), os.environ.get("ALERT_EMAIL_TO")
    if host and to:
        msg = EmailMessage()
        msg["Subject"] = message.splitlines()[0][:120]
        msg["From"] = os.environ.get("SMTP_USER", "wildfire-alerts")
        msg["To"] = to
        msg.set_content(message)
        with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", 587)), timeout=30) as s:
            s.starttls()
            if os.environ.get("SMTP_USER"):
                s.login(os.environ["SMTP_USER"], os.environ.get("SMTP_PASSWORD", ""))
            s.send_message(msg)
        sent.append("email")
    return sent
