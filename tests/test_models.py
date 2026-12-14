import numpy as np
import pandas as pd

from gridstress import metrics
from gridstress.backtest import Fold, run_lgbm_fold, score, split_origins
from gridstress.features import feature_columns, make_supervised
from gridstress.models.lgbm import LGBMQuantile
from gridstress.models.nbeats import NBeatsForecaster


def test_split_has_no_overlap(hourly):
    fold = Fold("t", "2024-09-15", "2024-09-22")
    tr, va, ca, te = split_origins(hourly.index, fold)
    # every training target (origin + 24h) ends before validation starts, and so on
    assert tr.max() + pd.Timedelta(hours=24) < va.min()
    assert va.max() + pd.Timedelta(hours=24) < ca.min()
    assert ca.max() + pd.Timedelta(hours=24) < te.min()


def test_lgbm_beats_naive_and_roundtrips(hourly, tmp_path):
    idx = hourly.index
    d_tr = make_supervised(hourly, origins=idx[200:900:2])
    d_te = make_supervised(hourly, origins=idx[1000:1200])
    feats = feature_columns(d_tr)
    m = LGBMQuantile(num_boost_round=200, early_stopping_rounds=20).fit(d_tr[feats], d_tr["y"], d_te[feats], d_te["y"])
    p = m.predict(d_te[feats])
    assert (p[0.1] <= p[0.5]).all() and (p[0.5] <= p[0.9]).all()
    assert metrics.mae(d_te["y"], p[0.5]) < metrics.mae(d_te["y"], d_te["y_same_hour_yday"])
    m.save(tmp_path)
    m2 = LGBMQuantile.load(tmp_path)
    assert np.allclose(m2.predict(d_te[feats]).to_numpy(), p.to_numpy())


def test_backtest_fold_end_to_end(hourly):
    params = {"learning_rate": 0.1, "num_leaves": 15, "min_data_in_leaf": 20}
    preds = run_lgbm_fold(hourly, Fold("t", "2024-09-15", "2024-09-21"), params, "demand_mw", train_stride=3)
    s = score(preds)
    assert {"model_mae", "ercot_mae", "naive24_mae", "cqr_cov80", "aci_cov80"} <= set(s.columns)
    assert s["n"].iloc[0] > 0


def test_nbeats_trains_and_predicts(hourly, tmp_path):
    idx = hourly.index
    m = NBeatsForecaster(epochs=2, hidden=64, n_blocks=2, batch_size=128).fit(hourly, idx[200:900], idx[950:1050])
    p = m.predict(hourly, idx[1100:1110])
    assert len(p) == 10 * 24
    assert (p[0.1] <= p[0.5]).all() and (p[0.5] <= p[0.9]).all()
    m.save(tmp_path)
    p2 = NBeatsForecaster.load(tmp_path).predict(hourly, idx[1100:1110])
    assert np.allclose(p[0.5], p2[0.5], rtol=1e-4)


def test_ensemble_averages_shared_forecasts():
    from gridstress.backtest import ensemble_raw

    def part(shift, n):
        t = pd.DataFrame({"origin": range(n), "h": 1, "y": 100.0})
        c = t.copy()
        for f in (t, c):
            f[0.1], f[0.5], f[0.9] = 90.0 + shift, 100.0 + shift, 110.0 + shift
        return t, c

    test, cal = ensemble_raw([part(0, 5), part(10, 4)])
    assert len(test) == 4 and len(cal) == 4  # only forecasts both models made
    assert (test[0.5] == 105.0).all() and (cal[0.9] == 115.0).all()
