"""Live job: pull fresh ERCOT + weather data, forecast the next 24 hours, score stress risk.

Runs in GitHub Actions on a schedule. Output:
- data/curated/forecast_latest.parquet   the newest 24-hour forecast with ranges and stress odds
- data/curated/forecast_log.parquet      every forecast ever issued, for live accuracy tracking
- data/curated/status_latest.json        ERCOT's current reserves (PRC) and condition
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import explain, storage, validation
from .config import ARTIFACT_DIR, CURATED_DIR, QUANTILES
from .features import make_supervised, prepare_hourly
from .models.lgbm import LGBMQuantile
from .stress import stress_probabilities

log = logging.getLogger(__name__)
TARGET = "demand_mw"


def refresh_inputs() -> dict:
    from .ingest import ercot_live, weather

    report: dict = {}
    load = ercot_live.recent_load(days=8)
    ren = ercot_live.recent_renewables(days=8)
    grid = load.merge(ren, on="time", how="left")
    grid["demand_forecast_mw"] = np.nan
    grid = grid[grid["time"] < pd.Timestamp.now(tz="UTC").floor("h")]  # drop the partial hour
    validation.validate_grid(grid)
    storage.upsert(grid, "grid_live")
    report["grid_live_last"] = str(grid["time"].max())

    cap = ercot_live.capacity_forecast()
    validation.validate_capacity(cap)
    storage.write(cap, "capacity_latest")
    report["capacity_hours"] = len(cap)

    status = ercot_live.current_status()
    (CURATED_DIR / "status_latest.json").write_text(json.dumps(status))
    report["prc_mw"] = status["prc_mw"]

    wx = weather.to_wide(weather.fetch_points("forecast", past_days=10, forecast_days=3))
    validation.validate_weather(wx)
    storage.write(wx, "weather_live")
    report["weather_until"] = str(wx.index.max())
    return report


def build_live_hourly() -> pd.DataFrame:
    grid_hist = storage.read("grid_hourly")
    live = storage.read("grid_live")
    for g in (grid_hist, live):
        g["time"] = pd.to_datetime(g["time"], utc=True)
    recent_start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=400)  # the yearly average needs a year
    grid = pd.concat([grid_hist[grid_hist["time"] >= recent_start], live], ignore_index=True)
    grid = grid.sort_values("time").drop_duplicates("time", keep="last")
    wx = storage.read("weather_live")
    wx.index = pd.to_datetime(wx.index, utc=True)
    return prepare_hourly(grid, wx, until=wx.index.max())


def forecast(hourly: pd.DataFrame, model_dir: Path = ARTIFACT_DIR / "champion") -> tuple[pd.DataFrame, list[dict]]:
    m = LGBMQuantile.load(model_dir)
    corr = {int(k): v for k, v in json.loads((model_dir / "conformal.json").read_text())["cqr"].items()}
    origin = hourly[TARGET].last_valid_index()
    X = make_supervised(hourly, TARGET, origins=pd.DatetimeIndex([origin]), with_target=False)
    p = m.predict(X[m.features])
    lo, mid, hi = QUANTILES
    out = pd.DataFrame(
        {
            "origin": X["origin"],
            "time": X["time"],
            "h": X["h"],
            "q_lo": p[lo],
            "q50": p[mid],
            "q_hi": p[hi],
        }
    )
    q = out["h"].map(corr).fillna(0).to_numpy()
    out["conf_lo"], out["conf_hi"] = out["q_lo"] - q, out["q_hi"] + q
    peak = int(out["q50"].idxmax())
    drivers = explain.top_drivers(m, X.loc[[peak], m.features])
    return out, drivers


def add_stress(fc: pd.DataFrame, cap: pd.DataFrame) -> pd.DataFrame:
    """Stress odds use the conformal band as the 10/90 quantiles of demand."""
    cap = cap.assign(time=pd.to_datetime(cap["time"], utc=True)).set_index("time")
    qdf = pd.DataFrame(
        {0.1: fc["conf_lo"].to_numpy(), 0.5: fc["q50"].to_numpy(), 0.9: fc["conf_hi"].to_numpy()},
        index=pd.DatetimeIndex(fc["time"]),
    )
    st = stress_probabilities(qdf, cap["available_capacity_mw"])
    st["ercot_load_forecast_mw"] = cap["ercot_load_forecast_mw"].reindex(st.index).to_numpy()
    return fc.set_index("time").join(st.drop(columns=["demand_p50"])).reset_index()


def run(skip_refresh: bool = False) -> dict:
    report = {} if skip_refresh else refresh_inputs()
    hourly = build_live_hourly()
    fc, drivers = forecast(hourly)
    fc = add_stress(fc, storage.read("capacity_latest"))
    fc["issued_at"] = pd.Timestamp.now(tz="UTC")
    storage.write(fc, "forecast_latest")
    storage.upsert(fc.assign(key=fc["origin"].astype(str) + "|" + fc["h"].astype(str)), "forecast_log", key="key")
    (CURATED_DIR / "drivers_latest.json").write_text(json.dumps(drivers))
    report.update(
        {
            "origin": str(fc["origin"].iloc[0]),
            "peak_q50_mw": float(fc["q50"].max()),
            "max_p_eea1": float(np.nanmax(fc["p_eea1"])) if fc["p_eea1"].notna().any() else None,
            "worst_level": _worst(fc["level"]),
        }
    )
    try:
        from . import feature_store

        report["feast"] = feast_check(hourly, feature_store)
    except Exception as exc:  # Feast is a consistency check here, never a blocker
        report["feast"] = f"skipped: {exc}"[:200]
    storage.push(["grid_live", "capacity_latest", "weather_live", "forecast_latest", "forecast_log"])
    return report


def feast_check(hourly: pd.DataFrame, fs_mod) -> str:
    """Materialise origin features to Feast's online store and confirm they match pandas."""
    from .features import origin_features

    fs_mod.write_source(hourly.loc[hourly.index <= hourly[TARGET].last_valid_index()])
    fs_mod.apply()
    origin = hourly[TARGET].last_valid_index()
    fs_mod.materialize(origin + pd.Timedelta(hours=1))
    online = fs_mod.online_origin_features()
    expect = origin_features(hourly)[["y_lag0", "y_roll24_mean"]].loc[origin]
    ok = (
        abs(online["y_lag0"][0] - expect["y_lag0"]) < 1
        and abs(online["y_roll24_mean"][0] - expect["y_roll24_mean"]) < 1
    )
    return "online features match" if ok else "MISMATCH between Feast online and pandas features"


def _worst(levels: pd.Series) -> str:
    order = ["Unknown", "Normal", "Tight", "EEA1", "EEA2", "EEA3"]
    return max(levels.fillna("Unknown"), key=lambda s: order.index(s) if s in order else 0)
