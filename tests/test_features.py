import numpy as np
import pandas as pd

from gridstress.features import feature_columns, make_supervised


def test_supervised_shape_and_no_leakage(hourly):
    origins = hourly.index[200:260]
    df = make_supervised(hourly, "demand_mw", origins=origins)
    assert set(df["h"]) == set(range(1, 25))
    assert (df["time"] - df["origin"] == pd.to_timedelta(df["h"], unit="h")).all()
    # target at T must equal the demand at T, and lag0 must be the demand at the origin
    y = hourly["demand_mw"]
    assert np.allclose(df["y"], y.reindex(df["time"]).to_numpy(), rtol=1e-6)
    assert np.allclose(df["y_lag0"], y.reindex(df["origin"]).to_numpy(), rtol=1e-6)
    # seasonal lags are never after the origin
    assert ((df["time"] - pd.Timedelta(hours=24)) <= df["origin"]).all()


def test_ercot_forecast_not_a_model_feature(hourly):
    df = make_supervised(hourly, "demand_mw", origins=hourly.index[200:210])
    feats = feature_columns(df)
    assert "ercot_forecast" not in feats and "y" not in feats and "time" not in feats


def test_inference_rows_without_target(hourly):
    origin = hourly.index[-30]
    df = make_supervised(hourly, "demand_mw", origins=pd.DatetimeIndex([origin]), with_target=False)
    assert len(df) == 24 and "y" not in df
