import numpy as np
import pandas as pd
import pytest

from gridstress.stress import level_from_reserves, prob_exceed, stress_probabilities


@pytest.mark.parametrize(
    "reserves,level",
    [(5000, "Normal"), (3400, "Tight"), (2400, "EEA1"), (1900, "EEA2"), (1400, "EEA3")],
)
def test_ercot_levels(reserves, level):
    assert level_from_reserves(reserves) == level


def test_prob_exceed_matches_quantiles():
    q = {0.1: 60_000, 0.5: 65_000, 0.9: 70_000}
    assert prob_exceed(q, 65_000) == pytest.approx(0.5)
    assert prob_exceed(q, 70_000) == pytest.approx(0.1)
    assert prob_exceed(q, 60_000) == pytest.approx(0.9)
    assert prob_exceed(q, 90_000) == 0.0
    assert prob_exceed(q, 30_000) == 1.0


def test_stress_probabilities_monotone_across_levels():
    t = pd.date_range("2025-08-01", periods=3, freq="h", tz="UTC")
    dq = pd.DataFrame({0.1: [80_000] * 3, 0.5: [83_000] * 3, 0.9: [86_000] * 3}, index=t)
    cap = pd.Series([88_000, 86_000, np.nan], index=t)
    st = stress_probabilities(dq, cap)
    ok = st.dropna(subset=["p_eea1"])
    assert (ok["p_tight"] >= ok["p_eea1"]).all()
    assert (ok["p_eea1"] >= ok["p_eea2"]).all() and (ok["p_eea2"] >= ok["p_eea3"]).all()
    assert st["level"].iloc[2] == "Unknown"
    assert st["level"].iloc[1] == "Tight"  # 86,000 - 83,000 = 3,000 MW
