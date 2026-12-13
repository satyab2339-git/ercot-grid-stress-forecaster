"""Assemble the hourly modelling table from curated Parquet files."""

from __future__ import annotations

import pandas as pd

from . import storage
from .features import prepare_hourly


def weather_frame(mode: str = "forecast_when_available") -> pd.DataFrame:
    """Weather input for training/backtests.

    forecast_when_available: archived Open-Meteo forecasts (2022+) where they exist, ERA5
    observations before that. Backtests from 2022 on are therefore scored with forecast
    weather, as the live system is. `observed` uses ERA5 everywhere (an upper bound).
    """
    obs = storage.read("weather_archive")
    obs.index = pd.to_datetime(obs.index, utc=True)
    if mode == "observed":
        return obs
    try:
        fc = storage.read("weather_hist_forecast")
    except FileNotFoundError:
        return obs
    fc.index = pd.to_datetime(fc.index, utc=True)
    fc = fc[fc.columns.intersection(obs.columns)]
    out = obs.copy()
    common = out.index.intersection(fc.index)
    out.loc[common, fc.columns] = fc.loc[common]
    extra = fc.index.difference(out.index)  # recent days ERA5 has not published yet
    return pd.concat([out, fc.loc[extra]]).sort_index()


def load_hourly(weather_mode: str = "forecast_when_available") -> pd.DataFrame:
    grid = storage.read("grid_hourly")
    grid["time"] = pd.to_datetime(grid["time"], utc=True)
    try:
        live = storage.read("grid_live")
        live["time"] = pd.to_datetime(live["time"], utc=True)
        newer = live[live["time"] > grid["time"].max()]
        grid = pd.concat([grid, newer], ignore_index=True)
    except Exception:
        pass
    return prepare_hourly(grid, weather_frame(weather_mode))
