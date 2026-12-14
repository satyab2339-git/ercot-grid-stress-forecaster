import numpy as np
import pandas as pd

from gridstress import events


def _history():
    """A year of flat 60 GW with one 75 GW spike per August day-pair, so the August rule is ~1.2x."""
    t = pd.date_range("2022-01-01", "2023-08-31 04:00", freq="h", tz="UTC")
    y = pd.Series(60_000.0, index=t)
    aug = (y.index.month == 8) & (y.index.hour == 21) & (y.index < pd.Timestamp("2023-08-01", tz="UTC"))
    y[aug & (y.index.day % 2 == 0)] = 75_000.0
    return y


def test_warning_counts():
    y_hist = _history()
    t = pd.date_range("2023-08-15 05:00", "2023-08-31 04:00", freq="h", tz="UTC")
    preds = pd.DataFrame({"time": t, "h": 24, "fold": "f", "f": 60_000.0})
    day = preds["time"].dt.tz_convert("US/Central").dt.date.astype(str)
    preds.loc[day.isin(["2023-08-17", "2023-08-20", "2023-08-22"]), "f"] = 90_000.0
    ev = events.evaluate(preds, y_hist, {"m": "f"})
    row = ev[ev["lead_h"] == 24].iloc[0]
    assert row["events_warned"] == 2  # Aug 17 and 20 are ERCOT conservation days
    assert row["false_warnings"] == 1  # Aug 22 is not
    s = events.summarize(ev)
    assert np.isfinite(s["recall"]).all()


def test_threshold_follows_load_growth():
    """The same relative peak must warn equally whether the grid is 60 GW or 80 GW on average."""
    y = _history()
    cut = pd.Timestamp("2023-08-15", tz="UTC")
    thr_small = events.seasonal_thresholds(y, cut)
    thr_big = events.seasonal_thresholds(y * 80 / 60, cut)
    np.testing.assert_allclose(thr_small[8], thr_big[8])
    assert 1.1 < thr_small[8] < 1.3
