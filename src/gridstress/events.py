"""Early-warning evaluation against ERCOT's own declared stress days.

ERCOT publishes the days it asked Texans to conserve power (and, in Feb 2021 and Sep 2023,
declared emergencies). We ask: from a forecast issued L hours ahead, would the forecast
daily peak have raised a warning for those days, and how often would it warn on other days?

Warning rule (same for every forecaster, set from data before the test window only): the
forecast daily peak, divided by the past year's average demand, reaches the 95th
percentile of that ratio in the same calendar month of earlier years. Dividing by the
past year's average keeps the rule fair as demand grows: a raw-MW threshold from 2019
would fire on nearly every summer day of 2025.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ERCOT_CONSERVATION_DAYS, TZ

LEADS = (24, 12, 6)


def daily_level(y: pd.Series) -> pd.Series:
    """Past-year average demand known at the start of each local day."""
    level = y.rolling(8760, min_periods=24 * 90).mean().tz_convert(TZ)
    d = level.resample("D").first().shift(1)
    d.index = d.index.date
    return d


def seasonal_thresholds(y: pd.Series, before: pd.Timestamp, pct: float = 0.95) -> pd.Series:
    """Per calendar month: the pct quantile of daily peak / past-year average, before `before`."""
    hist = y[y.index < before]
    peak = hist.tz_convert(TZ).resample("D").max()
    peak.index = peak.index.date
    ratio = (peak / daily_level(hist).reindex(peak.index)).dropna()
    month = pd.to_datetime(pd.Series(ratio.index)).dt.month.to_numpy()
    return ratio.groupby(month).quantile(pct)


def evaluate(preds: pd.DataFrame, y: pd.Series, columns: dict[str, str]) -> pd.DataFrame:
    """preds: backtest rows (origin, time, h, fold, + forecast columns). columns: label -> column."""
    events = set(pd.to_datetime(ERCOT_CONSERVATION_DAYS).date)
    rows = []
    level = daily_level(y)
    for fold, g in preds.groupby("fold"):
        start = pd.to_datetime(g["time"].min())
        thr = seasonal_thresholds(y, start)
        for lead in LEADS:
            gl = g[g["h"] == lead].copy()
            gl["day"] = pd.to_datetime(gl["time"]).dt.tz_convert(TZ).dt.date
            # only days fully covered by forecasts at this lead
            counts = gl.groupby("day")["time"].count()
            full_days = counts[counts >= 23].index
            gl = gl[gl["day"].isin(full_days)]
            for label, col in columns.items():
                if col not in gl or gl[col].isna().all():
                    continue
                peak = gl.groupby("day")[col].max()
                month = pd.to_datetime(pd.Series(peak.index)).dt.month.to_numpy()
                ratio = peak.to_numpy() / level.reindex(peak.index).to_numpy()
                warn = ratio >= thr.reindex(month).to_numpy()
                is_event = np.array([d in events for d in peak.index])
                rows.append(
                    {
                        "fold": fold,
                        "lead_h": lead,
                        "forecaster": label,
                        "event_days": int(is_event.sum()),
                        "events_warned": int((warn & is_event).sum()),
                        "other_days": int((~is_event).sum()),
                        "false_warnings": int((warn & ~is_event).sum()),
                    }
                )
    return pd.DataFrame(rows)


def summarize(ev: pd.DataFrame) -> pd.DataFrame:
    s = ev.groupby(["forecaster", "lead_h"])[["event_days", "events_warned", "other_days", "false_warnings"]].sum()
    s["recall"] = s["events_warned"] / s["event_days"].replace(0, np.nan)
    s["false_warning_rate"] = s["false_warnings"] / s["other_days"].replace(0, np.nan)
    return s.reset_index()
