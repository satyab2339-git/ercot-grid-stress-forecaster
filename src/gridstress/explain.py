"""SHAP explanations for the LightGBM median model."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Plain-language names for the dashboard.
FRIENDLY = {
    "wx_temperature_2m_wavg": "Forecast temperature (load-weighted)",
    "wx_apparent_temperature_wavg": "Forecast feels-like temperature",
    "wx_relative_humidity_2m_wavg": "Forecast humidity",
    "wx_cdd": "Cooling demand (degrees above 65F)",
    "wx_hdd": "Heating demand (degrees below 65F)",
    "wx_wind100_west": "West Texas wind speed",
    "wx_solar_rad_mean": "Sunshine (solar radiation)",
    "wx_temperature_2m_dallas": "Dallas temperature",
    "wx_temperature_2m_houston": "Houston temperature",
    "wx_cloud_cover_houston": "Houston cloud cover",
    "wx_temp_change_24h": "Temperature change vs yesterday",
    "y_lag0": "Demand right now",
    "y_same_hour_yday": "Demand same hour yesterday",
    "y_same_hour_lastweek": "Demand same hour last week",
    "y_roll24_mean": "Average demand last 24h",
    "y_roll24_max": "Peak demand last 24h",
    "y_roll168_mean": "Average demand last week",
    "y_roll8760_mean": "Average demand past year",
    "y_diff24": "Change vs 24h ago",
    "hour": "Hour of day",
    "dow": "Day of week",
    "h": "Hours ahead",
    "doy_sin": "Season",
    "doy_cos": "Season",
    "month": "Month",
    "is_weekend": "Weekend",
    "is_holiday": "Holiday",
}


def explainer(booster):
    import shap

    return shap.TreeExplainer(booster)


def shap_frame(model, X: pd.DataFrame, q: float = 0.5) -> pd.DataFrame:
    """SHAP values of the median model, in MW.

    The model works in ratios to the past year's average demand, so each row's values are
    scaled back by that row's average.
    """
    Xt = model.transform(X)
    vals = explainer(model.boosters[q]).shap_values(Xt)
    out = pd.DataFrame(vals, columns=Xt.columns, index=X.index)
    scale = model._scale(X)
    if scale is not None:
        out = out.mul(scale.to_numpy(), axis=0)
    return out


def global_importance(model, X: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    s = shap_frame(model, X).abs().mean().sort_values(ascending=False).head(top)
    return pd.DataFrame(
        {"feature": s.index, "mean_abs_shap_mw": s.to_numpy(), "label": [FRIENDLY.get(f, f) for f in s.index]}
    )


def top_drivers(model, x_row: pd.DataFrame, top: int = 5) -> list[dict]:
    """Biggest pushes up/down for one forecast, in MW."""
    v = shap_frame(model, x_row).iloc[0]
    order = np.argsort(-np.abs(v.to_numpy()))[:top]
    return [
        {
            "feature": v.index[i],
            "label": FRIENDLY.get(v.index[i], v.index[i]),
            "effect_mw": float(v.iloc[i]),
            "value": float(x_row.iloc[0][v.index[i]]),
        }
        for i in order
    ]
