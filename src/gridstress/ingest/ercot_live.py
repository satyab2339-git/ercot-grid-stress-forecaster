"""Live ERCOT data through the open-source `gridstatus` library (public ERCOT pages, no key).

What we pull each run:
- recent hourly system load (last ~7 days) for the model's lag features
- hourly wind and solar actuals, for net load
- ERCOT's hourly available-capacity forecast (next ~6 days), to turn demand into reserves
- ERCOT's current Physical Responsive Capability (PRC), the reserve value its EEA levels use
"""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)


def _client():
    import gridstatus  # imported lazily so tests and the API do not need it

    return gridstatus.Ercot()


def _hourly(df: pd.DataFrame, time_col: str, value_cols: dict[str, str]) -> pd.DataFrame:
    t = pd.to_datetime(df[time_col], utc=True).dt.floor("h")
    out = pd.DataFrame({"time": t})
    for src, dst in value_cols.items():
        out[dst] = pd.to_numeric(df[src], errors="coerce")
    return out.groupby("time", as_index=False).mean()


def recent_load(days: int = 7) -> pd.DataFrame:
    ercot = _client()
    end = pd.Timestamp.now(tz="US/Central").normalize()
    frames = []
    for d in pd.date_range(end - pd.Timedelta(days=days), end, freq="D"):
        try:
            date = "today" if d == end else d.strftime("%Y-%m-%d")
            frames.append(ercot.get_load(date))
        except Exception as exc:  # one missing day should not stop the run
            log.warning("load %s failed: %s", d.date(), exc)
    df = pd.concat(frames, ignore_index=True)
    return _hourly(df, "Interval Start", {"Load": "demand_mw"})


def recent_renewables(days: int = 3) -> pd.DataFrame:
    ercot = _client()
    start = pd.Timestamp.now(tz="US/Central").normalize() - pd.Timedelta(days=days)
    wind = ercot.get_wind_actual_and_forecast_hourly(start, end="today")
    solar = ercot.get_solar_actual_and_forecast_hourly(start, end="today")
    w = wind.dropna(subset=["GEN SYSTEM WIDE"]).drop_duplicates("Interval Start", keep="last")
    s = solar.dropna(subset=["GEN SYSTEM WIDE"]).drop_duplicates("Interval Start", keep="last")
    w = _hourly(w, "Interval Start", {"GEN SYSTEM WIDE": "wind_mw"})
    s = _hourly(s, "Interval Start", {"GEN SYSTEM WIDE": "solar_mw"})
    return w.merge(s, on="time", how="outer")


def capacity_forecast() -> pd.DataFrame:
    """ERCOT's hourly load forecast and available capacity for the coming days."""
    df = _client().get_available_seasonal_capacity_forecast("latest")
    cols = {c: c for c in df.columns}
    load_col = next(c for c in cols if "Load Forecast" in c)
    cap_col = next(c for c in cols if "Available Capacity" in c)
    return _hourly(
        df, "Interval Start", {load_col: "ercot_load_forecast_mw", cap_col: "available_capacity_mw"}
    )


def current_status() -> dict:
    s = _client().get_status("latest")
    return {
        "time": pd.Timestamp(s.time).tz_convert("UTC").isoformat(),
        "status": s.status,
        "prc_mw": float(s.reserves),
        "notes": list(s.notes or []),
    }


def rtm_hub_prices(year: int) -> pd.DataFrame:
    """Hourly real-time hub-average price, a market signal of scarcity (ORDC adders)."""
    df = _client().get_rtm_spp(year)
    df = df[df["Location"] == "HB_HUBAVG"]
    out = _hourly(df, "Interval Start", {"SPP": "rt_price_hubavg"})
    mx = df.assign(time=pd.to_datetime(df["Interval Start"], utc=True).dt.floor("h"))
    out["rt_price_hubavg_max"] = mx.groupby("time")["SPP"].max().to_numpy()
    return out
