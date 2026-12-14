"""Rolling-origin backtests across seasons, including heat waves and freezes.

For each fold the timeline is split with no overlap, all before the test window:

    [ train ............ ][ val 21d ][ calibration 45d ][ test window ]

- train/val: fit the model (val is only used for early stopping)
- calibration: fit conformal corrections (never seen in training)
- test: score the model, the baselines and ERCOT's own day-ahead forecast
Every fold retrains from scratch on all data before it (expanding window).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import conformal, metrics
from .config import QUANTILES
from .features import drop_load_shed, drop_load_shed_origins, feature_columns, make_supervised
from .models.lgbm import LGBMQuantile

log = logging.getLogger(__name__)

VAL_DAYS = 21
CAL_DAYS = 45


@dataclass(frozen=True)
class Fold:
    name: str
    start: str
    end: str
    note: str = ""


# Test windows chosen to cover every season and the named stress events.
FOLDS: tuple[Fold, ...] = (
    Fold(
        "2021-02 Winter Storm Uri", "2021-02-07", "2021-02-24", "observed weather (no archived forecasts before 2022)"
    ),
    Fold("2022-07 summer", "2022-07-01", "2022-07-29"),
    Fold("2022-12 Winter Storm Elliott", "2022-12-15", "2023-01-05"),
    Fold("2023-04 spring", "2023-04-01", "2023-04-29"),
    Fold("2023-08 heat wave", "2023-08-01", "2023-09-08"),
    Fold("2024-01 Winter Storm Heather", "2024-01-08", "2024-01-29"),
    Fold("2024-05 spring", "2024-05-01", "2024-05-29"),
    Fold("2024-08 summer", "2024-08-01", "2024-08-29"),
    Fold("2025-01 winter", "2025-01-06", "2025-02-03"),
    Fold("2025-07 summer", "2025-07-01", "2025-07-29"),
    Fold("2025-10 fall", "2025-10-01", "2025-10-29"),
    Fold("2026-02 winter", "2026-02-01", "2026-02-28"),
    Fold("2026-08 summer", "2026-08-01", "2026-08-29"),
)


def split_origins(index: pd.DatetimeIndex, fold: Fold):
    test_start = pd.Timestamp(fold.start, tz="UTC")
    test_end = pd.Timestamp(fold.end, tz="UTC")
    cal_start = test_start - pd.Timedelta(days=CAL_DAYS)
    val_start = cal_start - pd.Timedelta(days=VAL_DAYS)
    # origins whose 24h targets end before the next segment starts (no leakage)
    gap = pd.Timedelta(hours=24)
    train = index[index < val_start - gap]
    val = index[(index >= val_start) & (index < cal_start - gap)]
    cal = index[(index >= cal_start) & (index < test_start - gap)]
    test = index[(index >= test_start) & (index <= test_end)]
    return train, val, cal, test


def _baselines(df: pd.DataFrame) -> pd.DataFrame:
    df["naive24"] = df["y_same_hour_yday"]
    df["naive168"] = df["y_same_hour_lastweek"]
    return df


def run_lgbm_fold(hourly: pd.DataFrame, fold: Fold, params: dict, target: str, train_stride: int = 2) -> pd.DataFrame:
    test, cal = lgbm_raw(hourly, fold, params, target, train_stride)
    return _finish(test, cal, fold, "lightgbm")


def lgbm_raw(
    hourly: pd.DataFrame, fold: Fold, params: dict, target: str, train_stride: int = 2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw quantile forecasts on the test and calibration origins, before conformal steps."""
    idx = hourly.index[hourly[target].notna()]
    tr, va, ca, te = split_origins(idx, fold)
    tr = tr[::train_stride]
    d_tr = drop_load_shed(make_supervised(hourly, target, origins=tr))
    d_va = drop_load_shed(make_supervised(hourly, target, origins=va))
    d_ca = make_supervised(hourly, target, origins=ca)
    d_te = make_supervised(hourly, target, origins=te)
    feats = feature_columns(d_tr)
    m = LGBMQuantile(params=params).fit(d_tr[feats], d_tr["y"], d_va[feats], d_va["y"])
    cal = pd.concat([d_ca[["origin", "h", "y"]], m.predict(d_ca[feats])], axis=1)
    test = pd.concat(
        [
            d_te[["origin", "time", "h", "y", "ercot_forecast", "y_same_hour_yday", "y_same_hour_lastweek"]],
            m.predict(d_te[feats]),
        ],
        axis=1,
    )
    return test, cal


def run_nbeats_fold(hourly: pd.DataFrame, fold: Fold, target: str, epochs: int = 60) -> pd.DataFrame:
    test, cal = nbeats_raw(hourly, fold, target, epochs)
    return _finish(test, cal, fold, "nbeats")


def nbeats_raw(hourly: pd.DataFrame, fold: Fold, target: str, epochs: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .models.nbeats import NBeatsForecaster

    idx = hourly.index[hourly[target].notna()]
    tr, va, ca, te = split_origins(idx, fold)
    m = NBeatsForecaster(target=target, epochs=epochs).fit(
        hourly, drop_load_shed_origins(tr), drop_load_shed_origins(va)
    )
    y = hourly[target]

    def with_truth(p: pd.DataFrame) -> pd.DataFrame:
        p["y"] = y.reindex(p["time"]).to_numpy()
        return p

    cal = with_truth(m.predict(hourly, ca))
    test = with_truth(m.predict(hourly, te))
    t = test["time"]
    test["ercot_forecast"] = hourly["demand_forecast_mw"].reindex(t).to_numpy() if target == "demand_mw" else np.nan
    test["y_same_hour_yday"] = y.reindex(t - pd.Timedelta(hours=24)).to_numpy()
    test["y_same_hour_lastweek"] = y.reindex(t - pd.Timedelta(hours=168)).to_numpy()
    return test.dropna(subset=["y"]), cal.dropna(subset=["y"])


def ensemble_raw(
    parts: list[tuple[pd.DataFrame, pd.DataFrame]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average the quantiles of several models on the forecasts they share."""
    qs = list(QUANTILES)
    out = []
    for k in (0, 1):
        frames = [p[k] for p in parts]
        base = frames[0].drop(columns=qs)
        keys = ["origin", "h"]
        merged = base
        for i, f in enumerate(frames):
            merged = merged.merge(f[keys + qs].rename(columns={q: f"{q}__{i}" for q in qs}), on=keys, how="inner")
        for q in qs:
            merged[q] = merged[[f"{q}__{i}" for i in range(len(frames))]].mean(axis=1)
        merged = merged.drop(columns=[f"{q}__{i}" for q in qs for i in range(len(frames))])
        out.append(merged)
    return out[0], out[1]


def _finish(test: pd.DataFrame, cal: pd.DataFrame, fold: Fold, model: str) -> pd.DataFrame:
    lo, mid, hi = QUANTILES
    corr = conformal.fit_cqr(cal, alpha=0.2, lo=lo, hi=hi)
    test = conformal.apply_cqr(test, corr, lo=lo, hi=hi)
    scores = {
        h: conformal.cqr_scores(g["y"].to_numpy(), g[lo].to_numpy(), g[hi].to_numpy()) for h, g in cal.groupby("h")
    }
    test = conformal.aci_intervals(test, scores, alpha=0.2, lo=lo, hi=hi)
    test = _baselines(test)
    test["fold"] = fold.name
    test["model"] = model
    return test.rename(columns={lo: "q_lo", mid: "q50", hi: "q_hi"})


def score(preds: pd.DataFrame) -> pd.DataFrame:
    """Point and interval metrics per model and fold, plus 'ALL'."""
    rows = []
    for (model, fold), g in list(preds.groupby(["model", "fold"])) + [
        ((m, "ALL"), g) for m, g in preds.groupby("model")
    ]:
        rec = {"model": model, "fold": fold}
        for name, col in (
            ("model", "q50"),
            ("ercot", "ercot_forecast"),
            ("naive24", "naive24"),
            ("naive168", "naive168"),
        ):
            if col in g and g[col].notna().any():
                s = metrics.summarize(g, col)
                rec[f"{name}_mae"] = s["mae"]
                rec[f"{name}_mape"] = s["mape"]
        rec["pinball_avg"] = np.mean(
            [metrics.pinball(g["y"], g[c], q) for c, q in (("q_lo", 0.1), ("q50", 0.5), ("q_hi", 0.9))]
        )
        rec["raw_cov80"] = conformal.coverage(g["y"], g["q_lo"], g["q_hi"])
        rec["cqr_cov80"] = conformal.coverage(g["y"], g["conf_lo"], g["conf_hi"])
        rec["aci_cov80"] = conformal.coverage(g["y"], g["aci_lo"], g["aci_hi"])
        rec["cqr_width"] = float((g["conf_hi"] - g["conf_lo"]).mean())
        rec["n"] = len(g)
        rows.append(rec)
    return pd.DataFrame(rows)


def by_horizon(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, h), g in preds.groupby(["model", "h"]):
        rows.append(
            {
                "model": model,
                "h": h,
                "model_mae": metrics.mae(g["y"], g["q50"]),
                "ercot_mae": metrics.mae(
                    g.dropna(subset=["ercot_forecast"])["y"], g.dropna(subset=["ercot_forecast"])["ercot_forecast"]
                ),
                "naive24_mae": metrics.mae(g["y"], g["naive24"]),
                "cqr_cov80": conformal.coverage(g["y"], g["conf_lo"], g["conf_hi"]),
            }
        )
    return pd.DataFrame(rows)
