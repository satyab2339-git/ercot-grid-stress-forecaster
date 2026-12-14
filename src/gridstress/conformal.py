"""Conformal prediction on top of quantile forecasts.

1. Conformalized Quantile Regression (CQR, Romano et al. 2019), fitted per horizon on a
   held-out calibration window: widen (or narrow) the 10-90% band by the calibration
   quantile of the nonconformity scores, which gives a finite-sample coverage guarantee
   when calibration and test data are exchangeable.
2. Adaptive Conformal Inference (ACI, Gibbs & Candes 2021): time series are not
   exchangeable (weather regimes shift), so ACI updates the miscoverage level online from
   each realised error to hold long-run coverage near target under drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cqr_scores(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.maximum(lo - y, y - hi)


def fit_cqr(cal: pd.DataFrame, alpha: float = 0.2, lo: float = 0.1, hi: float = 0.9) -> dict[int, float]:
    """Per-horizon correction. cal needs columns: h, y, lo, hi (quantile column names)."""
    out = {}
    for h, g in cal.groupby("h"):
        s = cqr_scores(g["y"].to_numpy(), g[lo].to_numpy(), g[hi].to_numpy())
        n = len(s)
        level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        out[int(h)] = float(np.quantile(s, level, method="higher"))
    return out


def apply_cqr(pred: pd.DataFrame, corr: dict[int, float], lo: float = 0.1, hi: float = 0.9) -> pd.DataFrame:
    p = pred.copy()
    q = p["h"].map(corr).fillna(0.0).to_numpy()
    p["conf_lo"] = p[lo] - q
    p["conf_hi"] = p[hi] + q
    return p


def aci_intervals(
    df: pd.DataFrame,
    cal_scores: dict[int, np.ndarray],
    alpha: float = 0.2,
    gamma: float = 0.005,
    lo: float = 0.1,
    hi: float = 0.9,
) -> pd.DataFrame:
    """Online ACI per horizon. Only outcomes already realised at each origin are used.

    For horizon h, the error of the forecast made at origin t is known at t + h, so the
    update is applied with an h-step delay to avoid look-ahead.
    """
    out = []
    for h, g in df.sort_values("origin").groupby("h"):
        g = g.reset_index(drop=True)
        scores = list(cal_scores.get(int(h), np.array([0.0])))
        a_t = alpha
        # (index when realised, miss indicator, nonconformity score)
        pending: list[tuple[int, float, float]] = []
        widths = []
        for i, row in g.iterrows():
            # use only outcomes known by now: the forecast from origin j is realised at j + h
            for _, miss, score in [m for m in pending if m[0] <= i]:
                a_t = a_t + gamma * (alpha - miss)
                scores.append(score)
            pending = [m for m in pending if m[0] > i]
            scores = scores[-2000:]
            level = float(np.clip(1 - a_t, 0.0, 1.0))
            qhat = np.quantile(scores, level) if level < 1 else np.max(scores) * 1.5
            low, up = row[lo] - qhat, row[hi] + qhat
            miss = float(not (low <= row["y"] <= up))
            widths.append((low, up))
            score = cqr_scores(np.array([row["y"]]), np.array([row[lo]]), np.array([row[hi]]))[0]
            pending.append((i + int(h), miss, score))
        g["aci_lo"] = [w[0] for w in widths]
        g["aci_hi"] = [w[1] for w in widths]
        out.append(g)
    return pd.concat(out, ignore_index=True)


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean((y >= lo) & (y <= hi)))
