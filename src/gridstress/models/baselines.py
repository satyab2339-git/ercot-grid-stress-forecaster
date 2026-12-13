"""Baselines every model has to beat."""

from __future__ import annotations

import pandas as pd


def seasonal_naive_24h(df: pd.DataFrame) -> pd.Series:
    """Same hour yesterday (y at T-24). Known at origin for every horizon up to 24."""
    return df["y_same_hour_yday"]


def seasonal_naive_168h(df: pd.DataFrame) -> pd.Series:
    """Same hour last week."""
    return df["y_same_hour_lastweek"]


def ercot_day_ahead(df: pd.DataFrame) -> pd.Series:
    """ERCOT's own day-ahead demand forecast as reported to EIA (Form 930)."""
    return df["ercot_forecast"]
