"""Weather from Open-Meteo (free, no key).

Three endpoints, used for different jobs:
- archive:            ERA5 reanalysis (observed weather), used for training history.
- historical_forecast: weather *forecasts* as they were issued (2022+). Backtests use these,
                       so the model is scored with the same quality of weather it would
                       have had live. Using observed weather would overstate accuracy.
- forecast:           live forecast for the next days, used by the hourly job.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import requests

from ..config import RAW_DIR, WEATHER_POINTS, WEATHER_VARS

log = logging.getLogger(__name__)

ENDPOINTS = {
    "archive": "https://archive-api.open-meteo.com/v1/archive",
    "historical_forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",
    "forecast": "https://api.open-meteo.com/v1/forecast",
}


def _request(url: str, params: dict, retries: int = 6) -> dict:
    """GET with backoff on timeouts, rate limits (429) and server errors."""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=120)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r.json()
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
            last = exc
            wait = 30 * (attempt + 1)
            log.warning("Open-Meteo attempt %d failed (%s); retrying in %ss", attempt + 1, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Open-Meteo request failed after {retries} attempts") from last


def fetch_points(
    kind: str,
    start: str | None = None,
    end: str | None = None,
    forecast_days: int = 3,
    past_days: int = 0,
) -> pd.DataFrame:
    """Hourly weather for every point in long format: time, point, var columns (UTC)."""
    url = ENDPOINTS[kind]
    params = {
        "latitude": ",".join(str(p.lat) for p in WEATHER_POINTS),
        "longitude": ",".join(str(p.lon) for p in WEATHER_POINTS),
        "hourly": ",".join(WEATHER_VARS),
        "timezone": "UTC",
        "wind_speed_unit": "ms",
    }
    if kind == "forecast":
        params["forecast_days"] = forecast_days
        params["past_days"] = past_days
    else:
        params["start_date"], params["end_date"] = start, end
    payload = _request(url, params)
    items = payload if isinstance(payload, list) else [payload]
    frames = []
    for point, item in zip(WEATHER_POINTS, items, strict=True):
        h = item["hourly"]
        f = pd.DataFrame({v: h.get(v) for v in WEATHER_VARS})
        f["time"] = pd.to_datetime(h["time"], utc=True)
        f["point"] = point.name
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def fetch_chunked(kind: str, start: str, end: str, months: int = 3) -> pd.DataFrame:
    """Long date ranges in chunks to stay friendly with the free API."""
    edges = pd.date_range(start, end, freq=f"{months}MS").tolist()
    edges = (
        [pd.Timestamp(start)]
        + [e for e in edges if e > pd.Timestamp(start)]
        + [pd.Timestamp(end) + pd.Timedelta(days=1)]
    )
    cache = RAW_DIR / "openmeteo" / kind
    cache.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    out = []
    for a, b in zip(edges[:-1], edges[1:], strict=False):
        b_incl = (b - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        f = cache / f"{a:%Y%m%d}_{b_incl.replace('-', '')}.parquet"
        # Finished chunks are cached, so a run cut off by a timeout resumes where it stopped.
        if f.exists():
            out.append(pd.read_parquet(f))
            continue
        log.info("Open-Meteo %s %s..%s", kind, a.date(), b_incl)
        chunk = fetch_points(kind, a.strftime("%Y-%m-%d"), b_incl)
        if pd.Timestamp(b_incl) < today - pd.Timedelta(days=7):  # recent chunks may still be revised
            chunk.to_parquet(f, index=False)
        out.append(chunk)
        time.sleep(35)  # back-to-back calls tend to stall on the free API; a pause avoids that
    df = pd.concat(out, ignore_index=True)
    return df.drop_duplicates(["time", "point"]).reset_index(drop=True)


def to_wide(long_df: pd.DataFrame) -> pd.DataFrame:
    """One row per hour: per-point columns plus load-weighted Texas aggregates."""
    wide = long_df.pivot_table(index="time", columns="point", values=list(WEATHER_VARS))
    wide.columns = [f"{var}_{pt}" for var, pt in wide.columns]
    weights = {p.name: p.load_weight for p in WEATHER_POINTS}
    total = sum(weights.values())
    for var in ("temperature_2m", "apparent_temperature", "relative_humidity_2m"):
        cols = {pt: f"{var}_{pt}" for pt in weights if f"{var}_{pt}" in wide}
        acc = sum(wide[c].fillna(wide[c].mean()) * weights[pt] for pt, c in cols.items())
        wide[f"{var}_wavg"] = acc / total
    t = wide["temperature_2m_wavg"]
    wide["cdd"] = np.clip(t - 18.3, 0, None)  # cooling degrees vs 65F
    wide["hdd"] = np.clip(18.3 - t, 0, None)  # heating degrees vs 65F
    west = [c for c in wide if c.startswith("wind_speed_100m_") and c.split("_")[-1] in ("midland", "abilene")]
    wide["wind100_west"] = wide[west].mean(axis=1)
    rad = [c for c in wide if c.startswith("shortwave_radiation_")]
    wide["solar_rad_mean"] = wide[rad].mean(axis=1)
    return wide.sort_index()
