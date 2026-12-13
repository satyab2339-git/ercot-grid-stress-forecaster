import numpy as np
import pandas as pd

from gridstress import events


def test_warning_counts():
    t = pd.date_range("2023-08-15 05:00", "2023-08-31 04:00", freq="h", tz="UTC")
    y_hist = pd.Series(70_000.0, index=pd.date_range("2022-08-01", "2022-08-31", freq="h", tz="UTC"))
    y_hist.iloc[::24] = 80_000.0
    preds = pd.DataFrame({"time": t, "h": 24, "fold": "f", "f": 70_000.0})
    day = preds["time"].dt.tz_convert("US/Central").dt.date.astype(str)
    preds.loc[day.isin(["2023-08-17", "2023-08-20", "2023-08-22"]), "f"] = 90_000.0
    ev = events.evaluate(preds, y_hist, {"m": "f"})
    row = ev[ev["lead_h"] == 24].iloc[0]
    assert row["events_warned"] == 2  # Aug 17 and 20 are ERCOT conservation days
    assert row["false_warnings"] == 1  # Aug 22 is not
    s = events.summarize(ev)
    assert np.isfinite(s["recall"]).all()
