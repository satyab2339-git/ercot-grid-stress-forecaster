"""Streamlit dashboard: Texas grid stress outlook for the next 24 hours.

Reads from the FastAPI service when API_URL is set, otherwise straight from the Parquet
store (local files or the Hugging Face dataset).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridstress import storage  # noqa: E402
from gridstress.config import ARTIFACT_DIR, CURATED_DIR, EEA_THRESHOLDS_MW, REPORT_DIR  # noqa: E402

API_URL = os.environ.get("API_URL", "").rstrip("/")
COLORS = {
    "Normal": "#2e7d32",
    "Tight": "#f9a825",
    "EEA1": "#ef6c00",
    "EEA2": "#d84315",
    "EEA3": "#b71c1c",
    "Unknown": "#757575",
}

st.set_page_config(page_title="Texas Grid Stress Forecaster", page_icon="⚡", layout="wide")


@st.cache_data(ttl=300)
def load_forecast() -> pd.DataFrame:
    if API_URL:
        r = requests.get(f"{API_URL}/forecast", timeout=30)
        r.raise_for_status()
        df = pd.DataFrame(r.json()).rename(
            columns={
                "demand_mw": "q50",
                "range_low_mw": "conf_lo",
                "range_high_mw": "conf_hi",
                "available_capacity_mw": "capacity_mw",
                "reserves_mw": "reserves_p50",
                "hours_ahead": "h",
            }
        )
        df["time"] = pd.to_datetime(df["time"], utc=True)
        return df
    storage.pull("forecast_latest")
    return storage.read("forecast_latest")


@st.cache_data(ttl=300)
def load_json(name: str):
    p = CURATED_DIR / name
    if API_URL and name == "status_latest.json":
        try:
            return requests.get(f"{API_URL}/stress", timeout=30).json().get("ercot_now")
        except Exception:
            return None
    return json.loads(p.read_text()) if p.exists() else None


def level_badge(level: str) -> str:
    return f"<span style='background:{COLORS.get(level, '#757575')};color:white;padding:4px 10px;border-radius:6px;font-weight:600'>{level}</span>"


st.title("⚡ Texas Grid Stress Forecaster")
st.caption(
    "Forecasts ERCOT electricity demand for the next 24 hours, with calibrated ranges, and the chance that "
    "operating reserves drop under ERCOT's own emergency thresholds (EEA1 < 2,500 MW, EEA2 < 2,000 MW, EEA3 < 1,500 MW). "
    "A portfolio project; not an official ERCOT product."
)

try:
    fc = load_forecast()
except Exception as exc:
    st.error(f"No forecast available yet ({exc}).")
    st.stop()

fc = fc.sort_values("time")
local = fc["time"].dt.tz_convert("US/Central")
status = load_json("status_latest.json")

c1, c2, c3, c4 = st.columns(4)
worst = fc["level"].fillna("Unknown") if "level" in fc else pd.Series(["Unknown"])
order = ["Unknown", "Normal", "Tight", "EEA1", "EEA2", "EEA3"]
worst_level = max(worst, key=lambda s: order.index(s) if s in order else 0)
c1.markdown("**Next 24h outlook**<br>" + level_badge(worst_level), unsafe_allow_html=True)
c2.metric("Forecast peak demand", f"{fc['q50'].max():,.0f} MW", help="Median forecast")
if "p_eea1" in fc and fc["p_eea1"].notna().any():
    c3.metric("Highest chance of EEA1", f"{fc['p_eea1'].max():.1%}")
if status:
    c4.metric(
        "ERCOT reserves now (PRC)", f"{status['prc_mw']:,.0f} MW", help=f"ERCOT condition: {status.get('status')}"
    )

fig = go.Figure()
fig.add_trace(go.Scatter(x=local, y=fc["conf_hi"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
fig.add_trace(
    go.Scatter(
        x=local,
        y=fc["conf_lo"],
        fill="tonexty",
        fillcolor="rgba(25,118,210,0.18)",
        line=dict(width=0),
        name="80% range (conformal)",
    )
)
fig.add_trace(go.Scatter(x=local, y=fc["q50"], line=dict(color="#1976d2", width=3), name="Demand forecast"))
if "ercot_load_forecast_mw" in fc and fc["ercot_load_forecast_mw"].notna().any():
    fig.add_trace(
        go.Scatter(
            x=local, y=fc["ercot_load_forecast_mw"], line=dict(color="#616161", dash="dot"), name="ERCOT's forecast"
        )
    )
if "capacity_mw" in fc and fc["capacity_mw"].notna().any():
    fig.add_trace(go.Scatter(x=local, y=fc["capacity_mw"], line=dict(color="#2e7d32"), name="ERCOT available capacity"))
    fig.add_trace(
        go.Scatter(
            x=local,
            y=fc["capacity_mw"] - EEA_THRESHOLDS_MW["EEA1"],
            line=dict(color="#ef6c00", dash="dash"),
            name="EEA1 line (capacity - 2,500 MW)",
        )
    )
fig.update_layout(
    height=430,
    margin=dict(l=10, r=10, t=30, b=10),
    yaxis_title="MW",
    legend=dict(orientation="h", y=-0.2),
    hovermode="x unified",
)
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns([3, 2])
with left:
    st.subheader("Hour by hour")
    cols = {
        "h": "Hours ahead",
        "q50": "Demand (MW)",
        "conf_lo": "Low (MW)",
        "conf_hi": "High (MW)",
        "reserves_p50": "Reserves (MW)",
        "level": "Level",
        "p_tight": "P(Tight)",
        "p_eea1": "P(EEA1)",
    }
    t = (
        fc.assign(time=local.dt.strftime("%a %H:%M"))
        .set_index("time")[[c for c in cols if c in fc]]
        .rename(columns=cols)
    )
    st.dataframe(
        t.style.format(
            {k: "{:,.0f}" for k in ["Demand (MW)", "Low (MW)", "High (MW)", "Reserves (MW)"] if k in t}
            | {k: "{:.1%}" for k in ["P(Tight)", "P(EEA1)"] if k in t}
        ),
        use_container_width=True,
        height=420,
    )
with right:
    st.subheader("Why: drivers of the peak-hour forecast")
    drivers = load_json("drivers_latest.json")
    if drivers:
        d = pd.DataFrame(drivers).sort_values("effect_mw")
        bar = go.Figure(
            go.Bar(
                x=d["effect_mw"],
                y=d["label"],
                orientation="h",
                marker_color=["#c62828" if v > 0 else "#1565c0" for v in d["effect_mw"]],
            )
        )
        bar.update_layout(
            height=300, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="MW added (+) or removed (-) vs average"
        )
        st.plotly_chart(bar, use_container_width=True)
        st.caption("SHAP values from the LightGBM median model.")

st.subheader("How well does it work?")
bs = REPORT_DIR / "backtest_summary.csv"
if bs.exists():
    s = pd.read_csv(bs)
    allrow = s[s["fold"] == "ALL"]
    st.dataframe(allrow, use_container_width=True)
    st.caption(
        "Rolling backtests across 13 seasonal windows (2021-2026), including Winter Storm Uri, the Aug 2023 heat wave and Winter Storms Elliott and Heather. Full results in the README."
    )
meta = ARTIFACT_DIR / "champion" / "metadata.json"
if meta.exists():
    m = json.loads(meta.read_text())
    st.caption(
        f"Model trained {m['trained_at'][:10]} on data to {m['train_end'][:10]}. Last 14-day holdout MAE {m['holdout']['holdout_mae']:,.0f} MW."
    )
st.caption(
    "Data: ERCOT (via gridstatus), EIA Form 930, Open-Meteo. Forecast issued "
    + str(fc.get("issued_at", pd.Series([""])).iloc[0])[:16]
    + " UTC."
)
