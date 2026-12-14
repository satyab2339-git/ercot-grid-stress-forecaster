"""Feature engineering for direct multi-horizon forecasting.

Each training row is (origin time t, horizon h). Everything in the row must be known at t:
- target lags up to and including t (and seasonal lags T-24, T-168 which are <= t for h <= 24)
- weather *forecast* for the target hour T = t + h
- calendar features of T and the horizon h itself
One LightGBM model learns all 24 horizons at once (horizon is a feature), which shares
statistical strength across horizons and keeps one artifact to serve.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZONS, TZ

WEATHER_FEATURES = (
    "temperature_2m_wavg",
    "apparent_temperature_wavg",
    "relative_humidity_2m_wavg",
    "cdd",
    "hdd",
    "wind100_west",
    "solar_rad_mean",
    "temperature_2m_dallas",
    "temperature_2m_houston",
    "cloud_cover_houston",
)


def _holidays(index: pd.DatetimeIndex) -> np.ndarray:
    try:
        import holidays

        years = range(index.year.min(), index.year.max() + 1)
        us = holidays.US(years=years)
        return np.array([d in us for d in index.date], dtype=np.int8)
    except ImportError:  # pragma: no cover
        return np.zeros(len(index), dtype=np.int8)


def calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(TZ)
    doy = local.dayofyear.to_numpy()
    return pd.DataFrame(
        {
            "hour": local.hour,
            "dow": local.dayofweek,
            "month": local.month,
            "is_weekend": (local.dayofweek >= 5).astype(np.int8),
            "is_holiday": _holidays(local),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        },
        index=index,
    )


def prepare_hourly(grid: pd.DataFrame, weather: pd.DataFrame, until: pd.Timestamp | None = None) -> pd.DataFrame:
    """Join grid and weather on a complete hourly UTC index and fill short gaps.

    `until` extends the index past the last observation so that future hours carry the
    weather forecast (needed for live inference).
    """
    g = grid.set_index("time") if "time" in grid else grid
    end = max(g.index.max(), until) if until is not None else g.index.max()
    full = pd.date_range(g.index.min(), end, freq="h", tz="UTC")
    g = g.reindex(full)
    for c in ("demand_mw", "wind_mw", "solar_mw", "demand_forecast_mw"):
        if c in g:
            g[c] = g[c].interpolate(limit=3, limit_area="inside")
    g["net_load_mw"] = g["demand_mw"] - g["wind_mw"].fillna(0) - g["solar_mw"].fillna(0)
    w = weather.reindex(full).interpolate(limit=6)
    return g.join(w, how="left")


ORIGIN_FEATURES = (
    "y_lag0",
    "y_lag1",
    "y_lag2",
    "y_lag3",
    "y_lag6",
    "y_lag12",
    "y_lag23",
    "y_roll24_mean",
    "y_roll24_max",
    "y_roll168_mean",
    "y_roll8760_mean",
    "y_diff24",
    "temp_at_origin",
)


def origin_features(hourly: pd.DataFrame, target: str = "demand_mw") -> pd.DataFrame:
    """Features known at the forecast origin. Also the source table of the Feast feature view."""
    y = hourly[target]
    o = pd.DataFrame(index=hourly.index)
    o["y_lag0"] = y
    for k in (1, 2, 3, 6, 12, 23):
        o[f"y_lag{k}"] = y.shift(k)
    o["y_roll24_mean"] = y.rolling(24, min_periods=20).mean()
    o["y_roll24_max"] = y.rolling(24, min_periods=20).max()
    o["y_roll168_mean"] = y.rolling(168, min_periods=150).mean()
    # past-year average: the slow level (load growth) that the model scales by
    o["y_roll8760_mean"] = y.rolling(8760, min_periods=168).mean()  # shorter history: mean of what there is
    o["y_diff24"] = y - y.shift(24)
    o["temp_at_origin"] = hourly["temperature_2m_wavg"] if "temperature_2m_wavg" in hourly else np.nan
    return o


def make_supervised(
    hourly: pd.DataFrame,
    target: str = "demand_mw",
    horizons: list[int] = HORIZONS,
    origins: pd.DatetimeIndex | None = None,
    with_target: bool = True,
) -> pd.DataFrame:
    """Build the (origin, horizon) design matrix. Returns a frame with `origin`, `time`, `h`."""
    y = hourly[target]
    if origins is None:
        origins = hourly.index[hourly[target].notna()]
    origins = origins[origins >= hourly.index.min() + pd.Timedelta(hours=168)]

    o = origin_features(hourly, target).loc[origins]

    cal = calendar(hourly.index)
    wcols = [c for c in WEATHER_FEATURES if c in hourly]
    frames = []
    for h in horizons:
        t_idx = origins + pd.Timedelta(hours=h)
        f = o.copy()
        f["h"] = h
        f["time"] = t_idx
        f["y_same_hour_yday"] = y.reindex(t_idx - pd.Timedelta(hours=24)).to_numpy()
        f["y_same_hour_lastweek"] = y.reindex(t_idx - pd.Timedelta(hours=168)).to_numpy()
        wx = hourly[wcols].reindex(t_idx)
        for c in wcols:
            f[f"wx_{c}"] = wx[c].to_numpy()
        f["wx_temp_change_24h"] = (
            hourly["temperature_2m_wavg"].reindex(t_idx).to_numpy()
            - hourly["temperature_2m_wavg"].reindex(t_idx - pd.Timedelta(hours=24)).to_numpy()
        )
        c = cal.reindex(t_idx)
        for col in cal.columns:
            f[col] = c[col].to_numpy()
        if with_target:
            f["y"] = y.reindex(t_idx).to_numpy()
        if "demand_forecast_mw" in hourly:
            f["ercot_forecast"] = hourly["demand_forecast_mw"].reindex(t_idx).to_numpy()
        frames.append(f)
    out = pd.concat(frames)
    out.index.name = "origin"
    out = out.reset_index()
    num = out.select_dtypes("float64").columns
    out[num] = out[num].astype("float32")
    if with_target:
        out = out[out["y"].notna()]
    return out.reset_index(drop=True)


# Columns the model sees. `ercot_forecast` is kept out on purpose: ERCOT's own forecast is
# the baseline we compare against, so the model must not lean on it.
def feature_columns(df: pd.DataFrame) -> list[str]:
    drop = {"origin", "time", "y", "ercot_forecast"}
    return [c for c in df.columns if c not in drop]


def drop_load_shed(d: pd.DataFrame) -> pd.DataFrame:
    """Remove training rows whose target or recent inputs fall in a load-shed period."""
    from .config import LOAD_SHED_PERIODS

    keep = pd.Series(True, index=d.index)
    for a, b in LOAD_SHED_PERIODS:
        a, b = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
        keep &= ~d["time"].between(a, b)
        keep &= ~d["origin"].between(a, b + pd.Timedelta(hours=168))
    return d[keep.to_numpy()]


def drop_load_shed_origins(origins: pd.DatetimeIndex, horizon: int = 24) -> pd.DatetimeIndex:
    """Same rule for sequence models that train on whole windows of origins."""
    from .config import LOAD_SHED_PERIODS

    keep = pd.Series(True, index=origins)
    for a, b in LOAD_SHED_PERIODS:
        a, b = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
        keep &= ~((origins >= a - pd.Timedelta(hours=horizon)) & (origins <= b + pd.Timedelta(hours=168)))
    return origins[keep.to_numpy()]
