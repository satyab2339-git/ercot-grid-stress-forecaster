"""Clean raw EIA-930 rows before the Pandera contract runs.

EIA-930 has known glitches (zeros, one-hour spikes, unit slips). We null values that are
physically implausible or that jump far from their neighbours, then fill gaps of up to
three hours by interpolation. Counts are returned so each run reports what it changed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def clean_grid(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.copy().sort_values("time").drop_duplicates("time").reset_index(drop=True)
    full = pd.date_range(df.time.min(), df.time.max(), freq="h", tz="UTC")
    df = df.set_index("time").reindex(full)
    df.index.name = "time"
    stats = {"hours_missing_before": int(df["demand_mw"].isna().sum())}

    d = df["demand_mw"]
    bad = (d < 15_000) | (d > 120_000)
    # spikes: more than 15% away from the centred 5-hour median
    med = d.rolling(5, center=True, min_periods=3).median()
    bad |= (d - med).abs() > 0.15 * med
    stats["demand_values_nulled"] = int(bad.sum())
    df.loc[bad, "demand_mw"] = np.nan

    f = df["demand_forecast_mw"]
    badf = (f < 15_000) | (f > 120_000)
    stats["forecast_values_nulled"] = int(badf.sum())
    df.loc[badf, "demand_forecast_mw"] = np.nan

    for c in ("wind_mw", "solar_mw"):
        df.loc[(df[c] < -500) | (df[c] > 50_000), c] = np.nan
        df[c] = df[c].clip(lower=0)

    for c in ("demand_mw", "demand_forecast_mw", "wind_mw", "solar_mw"):
        df[c] = df[c].interpolate(limit=3, limit_area="inside")
    stats["hours_missing_after"] = int(df["demand_mw"].isna().sum())
    return df.reset_index(), stats
