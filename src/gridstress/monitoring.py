"""Monitoring: Evidently data-drift reports and live forecast accuracy.

Two signals decide whether the weekly retrain is urgent:
- data drift: input features of the last 7 days vs the model's training reference
- performance: live MAE of the last 7 days vs the backtest MAE (`perf_ratio`)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Seasonal features drift by design (summer vs winter); we watch the weather and load
# inputs whose relationship to demand the model has learned.
DRIFT_COLUMNS = (
    "y_lag0",
    "y_roll24_mean",
    "wx_temperature_2m_wavg",
    "wx_relative_humidity_2m_wavg",
    "wx_wind100_west",
    "wx_solar_rad_mean",
)


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, out_dir: Path) -> dict:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    cols = [c for c in DRIFT_COLUMNS if c in reference and c in current]
    snap = Report([DataDriftPreset(columns=cols)]).run(
        current_data=current[cols].astype(float), reference_data=reference[cols].astype(float)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    snap.save_html(str(out_dir / "drift_report.html"))
    summary = {"columns": {}, "drifted_share": None}
    for m in snap.dict()["metrics"]:
        name, val = m["metric_name"], m["value"]
        if name.startswith("DriftedColumnsCount"):
            summary["drifted_share"] = float(val["share"])
            summary["drifted_count"] = int(val["count"])
        elif name.startswith("ValueDrift"):
            col = m["config"]["column"]
            summary["columns"][col] = {"score": float(val), "method": m["config"].get("method")}
    (out_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def live_accuracy(forecast_log: pd.DataFrame, actuals: pd.Series, days: int = 7) -> dict:
    """Score logged live forecasts once their target hour has passed."""
    if forecast_log.empty:
        return {"n": 0}
    f = forecast_log.copy()
    f["time"] = pd.to_datetime(f["time"], utc=True)
    f["y"] = actuals.reindex(f["time"]).to_numpy()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    f = f[(f["time"] >= cutoff) & f["y"].notna()]
    if f.empty:
        return {"n": 0}
    err = (f["y"] - f["q50"]).abs()
    cov = ((f["y"] >= f["conf_lo"]) & (f["y"] <= f["conf_hi"])).mean()
    return {
        "n": int(len(f)),
        "mae": float(err.mean()),
        "mape": float((err / f["y"]).mean() * 100),
        "cov80": float(cov),
        "mae_by_h": {int(h): float(g.mean()) for h, g in err.groupby(f["h"])},
    }


def needs_retrain(drift: dict, live: dict, backtest_mae: float, ratio: float = 1.3) -> tuple[bool, str]:
    if live.get("n", 0) >= 24 * 24 and live["mae"] > ratio * backtest_mae:
        return True, f"live MAE {live['mae']:.0f} MW is over {ratio}x backtest MAE {backtest_mae:.0f} MW"
    if (drift.get("drifted_share") or 0) >= 0.5:
        return True, f"{drift['drifted_share']:.0%} of watched inputs drifted"
    return False, "no trigger"


def nan_to_none(o):
    if isinstance(o, float) and np.isnan(o):
        return None
    return o
