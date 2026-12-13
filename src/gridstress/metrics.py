from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y, p) -> float:
    return float(np.nanmean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.nanmean((np.asarray(y) - np.asarray(p)) ** 2)))


def mape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.nanmean(np.abs(y - p) / np.abs(y)) * 100)


def pinball(y, p, q: float) -> float:
    d = np.asarray(y) - np.asarray(p)
    return float(np.nanmean(np.maximum(q * d, (q - 1) * d)))


def summarize(df: pd.DataFrame, pred_col: str, y_col: str = "y") -> dict:
    m = df[[y_col, pred_col]].dropna()
    return {
        "mae": mae(m[y_col], m[pred_col]),
        "rmse": rmse(m[y_col], m[pred_col]),
        "mape": mape(m[y_col], m[pred_col]),
        "n": int(len(m)),
    }
