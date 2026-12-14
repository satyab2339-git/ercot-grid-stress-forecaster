"""Level scaling, load-shed filtering, SHAP in MW, and the results renderer."""

import json

import numpy as np
import pandas as pd

from gridstress import explain
from gridstress.features import drop_load_shed, drop_load_shed_origins, feature_columns, make_supervised
from gridstress.models.lgbm import LGBMQuantile


def _fit(hourly, n=1200):
    idx = hourly.index[hourly["demand_mw"].notna()]
    d = make_supervised(hourly, "demand_mw", origins=idx[200:n:2])
    feats = feature_columns(d)
    m = LGBMQuantile(num_boost_round=150).fit(d[feats], d["y"])
    return m, d, feats


def test_scale_feature_is_used_and_not_a_model_input(hourly):
    m, d, feats = _fit(hourly)
    assert m.scale_col == "y_roll8760_mean"
    assert m.scale_col in feats and m.scale_col not in m.model_features
    Xt = m.transform(d[feats].head(5))
    ratio = d["y_lag0"].head(5) / d["y_roll8760_mean"].head(5)
    np.testing.assert_allclose(Xt["y_lag0"], ratio)
    assert Xt["wx_temperature_2m_wavg"].equals(d["wx_temperature_2m_wavg"].head(5))  # weather untouched


def test_scaled_model_follows_load_growth(hourly):
    """Doubling every demand value should double the forecast: the model is level-free."""
    m, d, feats = _fit(hourly)
    X = d[feats].tail(200)
    X2 = X.copy()
    for c in feats:
        if c.startswith("y_"):
            X2[c] = X2[c] * 2
    np.testing.assert_allclose(m.predict(X2).to_numpy(), 2 * m.predict(X).to_numpy(), rtol=1e-9)


def test_scale_col_survives_save_and_load(hourly, tmp_path):
    m, d, feats = _fit(hourly)
    m.save(tmp_path)
    assert json.loads((tmp_path / "lgbm_meta.json").read_text())["scale_col"] == "y_roll8760_mean"
    m2 = LGBMQuantile.load(tmp_path)
    np.testing.assert_allclose(m2.predict(d[feats].tail(50)).to_numpy(), m.predict(d[feats].tail(50)).to_numpy())


def test_shap_values_add_up_to_the_forecast_in_mw(hourly):
    m, d, feats = _fit(hourly)
    X = d[feats].tail(20)
    sv = explain.shap_frame(m, X)
    base = explain.explainer(m.boosters[0.5]).expected_value
    pred = m.predict(X)[0.5].to_numpy()
    scale = X["y_roll8760_mean"].to_numpy()
    np.testing.assert_allclose(sv.sum(axis=1).to_numpy() + base * scale, pred, rtol=1e-4)
    top = explain.top_drivers(m, X.tail(1), top=3)
    assert len(top) == 3 and all(isinstance(t["effect_mw"], float) for t in top)


def test_load_shed_rows_are_dropped():
    t = pd.date_range("2021-02-10", "2021-03-10", freq="h", tz="UTC")
    d = pd.DataFrame({"origin": t, "time": t + pd.Timedelta(hours=3)})
    kept = drop_load_shed(d)
    shed = (kept["time"] >= "2021-02-14 18:00") & (kept["time"] <= "2021-02-20 00:00")
    assert not shed.any()
    assert kept["origin"].min() < pd.Timestamp("2021-02-14", tz="UTC")  # before the storm is kept
    assert kept["origin"].max() > pd.Timestamp("2021-03-01", tz="UTC")  # a week after is kept
    o = drop_load_shed_origins(pd.DatetimeIndex(t))
    assert not ((o >= pd.Timestamp("2021-02-14", tz="UTC")) & (o <= pd.Timestamp("2021-02-26", tz="UTC"))).any()


def test_results_renderer(tmp_path):
    import subprocess
    import sys

    rep = tmp_path / "reports"
    rep.mkdir()
    rows = []
    for fold in ("w1", "ALL"):
        for model in ("lightgbm", "nbeats"):
            rows.append(
                dict(
                    model=model,
                    fold=fold,
                    model_mae=1000.0,
                    model_mape=2.0,
                    ercot_mae=1500.0,
                    ercot_mape=3.0,
                    naive24_mae=2000.0,
                    naive24_mape=4.0,
                    naive168_mae=2500.0,
                    naive168_mape=5.0,
                    pinball_avg=300.0,
                    raw_cov80=0.7,
                    cqr_cov80=0.8,
                    aci_cov80=0.79,
                    cqr_width=3000.0,
                    n=100,
                )
            )
    pd.DataFrame(rows).to_csv(rep / "backtest_summary.csv", index=False)
    pd.DataFrame(
        [
            dict(model=m, h=h, model_mae=900.0, ercot_mae=1400.0, naive24_mae=1900.0, cqr_cov80=0.8)
            for m in ("lightgbm", "nbeats")
            for h in (1, 24)
        ]
    ).to_csv(rep / "backtest_by_horizon.csv", index=False)
    out = tmp_path / "RESULTS.md"
    subprocess.run(
        [sys.executable, "scripts/results_md.py", "--reports", str(rep), "--out", str(out)],
        check=True,
        capture_output=True,
    )
    text = out.read_text()
    assert "| LightGBM quantile | 1,000 | 2.00% | 70.0% | 80.0% | 79.0% |" in text
    assert "ERCOT day-ahead forecast | 1,500" in text
