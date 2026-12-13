"""FastAPI service for the ERCOT grid stress forecaster.

Reads the newest forecast written by the scheduled live job (local files, or the Hugging Face
dataset when HF_DATASET_REPO is set) and serves it with ranges, stress odds and explanations.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from gridstress import storage
from gridstress.config import ARTIFACT_DIR, CURATED_DIR, EEA_THRESHOLDS_MW, REPORT_DIR
from gridstress.stress import TIGHT_MW

app = FastAPI(
    title="ERCOT Grid Stress Forecaster",
    version="1.0.0",
    description="Hourly ERCOT demand forecasts 1-24h ahead with calibrated ranges and the "
    "probability that operating reserves fall under ERCOT's emergency (EEA) thresholds.",
)

CACHE_TTL_S = 300
_cache: dict[str, tuple[float, object]] = {}


def _cached(key: str, loader):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL_S:
        return hit[1]
    val = loader()
    _cache[key] = (time.time(), val)
    return val


def _forecast() -> pd.DataFrame:
    def load():
        storage.pull("forecast_latest")
        return storage.read("forecast_latest")

    try:
        return _cached("forecast", load)
    except FileNotFoundError as exc:
        raise HTTPException(503, "no forecast published yet") from exc


def _json_file(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


class HourForecast(BaseModel):
    time: str
    hours_ahead: int
    demand_mw: float
    range_low_mw: float
    range_high_mw: float
    available_capacity_mw: float | None
    reserves_mw: float | None
    level: str | None
    p_tight: float | None
    p_eea1: float | None
    p_eea2: float | None
    p_eea3: float | None


def _num(v):
    return None if pd.isna(v) else float(v)


@app.get("/health")
def health() -> dict:
    model = ARTIFACT_DIR / "champion" / "metadata.json"
    return {"status": "ok", "model_loaded": model.exists()}


@app.get("/forecast", response_model=list[HourForecast])
def forecast() -> list[HourForecast]:
    fc = _forecast()
    return [
        HourForecast(
            time=pd.Timestamp(r.time).isoformat(),
            hours_ahead=int(r.h),
            demand_mw=float(r.q50),
            range_low_mw=float(r.conf_lo),
            range_high_mw=float(r.conf_hi),
            available_capacity_mw=_num(getattr(r, "capacity_mw", None)),
            reserves_mw=_num(getattr(r, "reserves_p50", None)),
            level=getattr(r, "level", None),
            p_tight=_num(getattr(r, "p_tight", None)),
            p_eea1=_num(getattr(r, "p_eea1", None)),
            p_eea2=_num(getattr(r, "p_eea2", None)),
            p_eea3=_num(getattr(r, "p_eea3", None)),
        )
        for r in fc.itertuples()
    ]


@app.get("/stress")
def stress() -> dict:
    fc = _forecast()
    worst = fc.loc[fc["p_eea1"].fillna(0).idxmax()] if "p_eea1" in fc else None
    return {
        "issued_at": str(fc["issued_at"].iloc[0]) if "issued_at" in fc else None,
        "ercot_now": _json_file(CURATED_DIR / "status_latest.json"),
        "max_p_eea1_next_24h": _num(fc["p_eea1"].max()) if "p_eea1" in fc else None,
        "riskiest_hour": None if worst is None else pd.Timestamp(worst["time"]).isoformat(),
        "thresholds_mw": {"Tight (early warning, ours)": TIGHT_MW, **EEA_THRESHOLDS_MW},
        "definition": "Reserves = ERCOT's forecast available capacity minus forecast demand. "
        "EEA levels are ERCOT's: EEA1 < 2,500 MW, EEA2 < 2,000 MW, EEA3 < 1,500 MW.",
    }


@app.get("/explain")
def explain() -> dict:
    return {
        "peak_hour_drivers": _json_file(CURATED_DIR / "drivers_latest.json"),
        "global_importance": pd.read_csv(ARTIFACT_DIR / "champion" / "shap_global.csv").to_dict("records")
        if (ARTIFACT_DIR / "champion" / "shap_global.csv").exists()
        else None,
    }


@app.get("/model")
def model() -> dict:
    meta = _json_file(ARTIFACT_DIR / "champion" / "metadata.json")
    if meta is None:
        raise HTTPException(503, "no model")
    return meta


@app.get("/backtest")
def backtest_results() -> dict:
    p = REPORT_DIR / "backtest_summary.csv"
    if not p.exists():
        raise HTTPException(404, "no backtest yet")
    return {"summary": pd.read_csv(p).to_dict("records")}
