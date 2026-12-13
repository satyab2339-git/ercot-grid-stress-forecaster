"""Turn forecasts into grid stress levels using ERCOT's own reserve thresholds.

ERCOT declares Energy Emergency Alerts (EEA) from its operating reserves (PRC):
EEA1 < 2,500 MW, EEA2 < 2,000 MW, EEA3 < 1,500 MW. Live, ERCOT publishes an hourly
forecast of available capacity. Reserves at a future hour are then roughly
``available_capacity - demand``. We forecast demand as a distribution (quantiles),
so the probability that reserves fall under each threshold is the probability that
demand exceeds ``capacity - threshold``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EEA_THRESHOLDS_MW

LEVELS = ("Normal", "Tight", "EEA1", "EEA2", "EEA3")
# "Tight" is our early-warning band: reserves forecast under 3,500 MW, i.e. within
# 1,000 MW of ERCOT's EEA1 line. It is labelled as ours, not as an ERCOT level.
TIGHT_MW = 3500.0


def level_from_reserves(reserves_mw: float) -> str:
    """Map an operating-reserve value (MW) to a stress level."""
    if np.isnan(reserves_mw):
        return "Unknown"
    if reserves_mw < EEA_THRESHOLDS_MW["EEA3"]:
        return "EEA3"
    if reserves_mw < EEA_THRESHOLDS_MW["EEA2"]:
        return "EEA2"
    if reserves_mw < EEA_THRESHOLDS_MW["EEA1"]:
        return "EEA1"
    if reserves_mw < TIGHT_MW:
        return "Tight"
    return "Normal"


def prob_exceed(quantiles: dict[float, float], value: float) -> float:
    """P(Y > value) from a few predictive quantiles, by linear interpolation of the CDF.

    Tails beyond the outer quantiles are extrapolated linearly and clipped to [0, 1].
    """
    qs = np.array(sorted(quantiles))
    xs = np.array([quantiles[q] for q in qs])
    xs = np.maximum.accumulate(xs)  # guard against quantile crossing
    if np.allclose(xs[-1], xs[0]):
        return float(value < xs[0])
    if value <= xs[0]:
        slope = (qs[1] - qs[0]) / max(xs[1] - xs[0], 1e-9)
        cdf = qs[0] - slope * (xs[0] - value)
    elif value >= xs[-1]:
        slope = (qs[-1] - qs[-2]) / max(xs[-1] - xs[-2], 1e-9)
        cdf = qs[-1] + slope * (value - xs[-1])
    else:
        cdf = float(np.interp(value, xs, qs))
    return float(np.clip(1.0 - cdf, 0.0, 1.0))


def stress_probabilities(
    demand_quantiles: pd.DataFrame, capacity_mw: pd.Series
) -> pd.DataFrame:
    """Probability of each ERCOT reserve level per forecast hour.

    demand_quantiles: index = target time, columns = quantile levels (e.g. 0.1, 0.5, 0.9).
    capacity_mw: ERCOT's forecast of available capacity, same index.
    """
    out = []
    for ts, row in demand_quantiles.iterrows():
        cap = capacity_mw.get(ts, np.nan)
        q = {float(k): float(v) for k, v in row.items()}
        rec = {"time": ts, "capacity_mw": cap, "demand_p50": q.get(0.5, np.nan)}
        if np.isnan(cap):
            rec.update({f"p_{name.lower()}": np.nan for name in ("Tight", *EEA_THRESHOLDS_MW)})
            rec["reserves_p50"] = np.nan
            rec["level"] = "Unknown"
        else:
            rec["p_tight"] = prob_exceed(q, cap - TIGHT_MW)
            for name, thr in EEA_THRESHOLDS_MW.items():
                rec[f"p_{name.lower()}"] = prob_exceed(q, cap - thr)
            rec["reserves_p50"] = cap - q.get(0.5, np.nan)
            rec["level"] = level_from_reserves(rec["reserves_p50"])
        out.append(rec)
    return pd.DataFrame(out).set_index("time")
