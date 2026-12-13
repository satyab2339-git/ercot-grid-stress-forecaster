"""Historical ERCOT demand, ERCOT's own day-ahead demand forecast, wind and solar.

Source: EIA Form 930 six-month "BALANCE" files, free and keyless, published by the
U.S. Energy Information Administration. ERCOT reports as balancing authority "ERCO".
The "Demand Forecast" column is the day-ahead forecast ERCOT submits to EIA, which we
use as the industry baseline in backtests.
"""

from __future__ import annotations

import io
import logging
import re

import pandas as pd
import requests

log = logging.getLogger(__name__)

BASE = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{year}_{half}.csv"
HALVES = ("Jan_Jun", "Jul_Dec")

# Column name patterns, tolerant to EIA's renames ("(Adjusted)", "(Imputed)", etc.).
PATTERNS = {
    "demand_forecast_mw": r"^demand forecast \(mw\)$",
    "demand_mw": r"^demand \(mw\)( \(adjusted\))?$",
    "net_generation_mw": r"^net generation \(mw\)( \(adjusted\))?$",
    "wind_mw": r"^net generation \(mw\) from wind( \(adjusted\))?$",
    "solar_mw": r"^net generation \(mw\) from solar( \(adjusted\))?$",
    "gas_mw": r"^net generation \(mw\) from natural gas( \(adjusted\))?$",
    "coal_mw": r"^net generation \(mw\) from coal( \(adjusted\))?$",
    "nuclear_mw": r"^net generation \(mw\) from nuclear( \(adjusted\))?$",
}


def _pick(columns: list[str], pattern: str) -> str | None:
    """Prefer the adjusted variant when EIA provides both raw and adjusted columns."""
    hits = [c for c in columns if re.match(pattern, c.strip().lower())]
    if not hits:
        return None
    adjusted = [c for c in hits if "adjusted" in c.lower()]
    return adjusted[0] if adjusted else hits[0]


def parse_balance_csv(text: str, ba: str = "ERCO") -> pd.DataFrame:
    """Parse one EIA-930 balance CSV into an hourly UTC frame for one balancing authority."""
    df = pd.read_csv(io.StringIO(text), low_memory=False, thousands=",")
    df.columns = [c.strip() for c in df.columns]
    ba_col = _pick(list(df.columns), r"^balancing authority$")
    utc_col = _pick(list(df.columns), r"^utc time at end of hour$")
    if ba_col is None or utc_col is None:
        raise ValueError("unexpected EIA-930 layout: missing BA or UTC time column")
    df = df[df[ba_col].astype(str).str.strip() == ba]
    out = pd.DataFrame(
        {"time": pd.to_datetime(df[utc_col], utc=True, format="mixed") - pd.Timedelta(hours=1)}
    )
    for name, pat in PATTERNS.items():
        col = _pick(list(df.columns), pat)
        out[name] = pd.to_numeric(df[col], errors="coerce").to_numpy() if col else float("nan")
    # time = start of the hour (UTC); EIA labels the end of the hour.
    return out.sort_values("time").drop_duplicates("time").reset_index(drop=True)


def fetch_half_year(year: int, half: str, session: requests.Session | None = None) -> pd.DataFrame:
    url = BASE.format(year=year, half=half)
    s = session or requests.Session()
    log.info("EIA-930 GET %s", url)
    r = s.get(url, timeout=180, headers={"User-Agent": "grid-stress-forecaster/1.0"})
    if r.status_code == 404:
        log.warning("not published yet: %s", url)
        return pd.DataFrame()
    r.raise_for_status()
    return parse_balance_csv(r.text)


def fetch_range(start_year: int, end_year: int) -> pd.DataFrame:
    s = requests.Session()
    parts = [fetch_half_year(y, h, s) for y in range(start_year, end_year + 1) for h in HALVES]
    parts = [p for p in parts if not p.empty]
    df = pd.concat(parts, ignore_index=True)
    return df.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
