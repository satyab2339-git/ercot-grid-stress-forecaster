import numpy as np
import pandas as pd

from gridstress import conformal


def _frame(n, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 1.0 * scale, n)
    # quantile model that is too narrow on purpose (claims 80% but covers ~50%)
    return pd.DataFrame(
        {
            "origin": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
            "h": 1,
            "y": y,
            0.1: -0.67,
            0.5: 0.0,
            0.9: 0.67,
        }
    )


def test_cqr_restores_coverage():
    cal, test = _frame(2000, 0), _frame(5000, 1)
    raw = conformal.coverage(test["y"], test[0.1], test[0.9])
    corr = conformal.fit_cqr(cal, alpha=0.2)
    out = conformal.apply_cqr(test, corr)
    cov = conformal.coverage(out["y"], out["conf_lo"], out["conf_hi"])
    assert raw < 0.6
    assert 0.77 <= cov <= 0.83


def test_aci_tracks_coverage_under_shift():
    cal = _frame(1000, 0)
    test = _frame(3000, 2, scale=2.0)  # variance doubles after calibration
    scores = {1: conformal.cqr_scores(cal["y"].to_numpy(), cal[0.1].to_numpy(), cal[0.9].to_numpy())}
    cqr = conformal.apply_cqr(test, conformal.fit_cqr(cal, 0.2))
    aci = conformal.aci_intervals(test, scores, alpha=0.2, gamma=0.01)
    cov_cqr = conformal.coverage(cqr["y"], cqr["conf_lo"], cqr["conf_hi"])
    cov_aci = conformal.coverage(aci["y"], aci["aci_lo"], aci["aci_hi"])
    assert cov_aci > cov_cqr
    assert abs(cov_aci - 0.8) < 0.05


def test_aci_uses_no_future_outcomes():
    """An interval issued at origin i may only depend on outcomes realised by then (j + h <= i)."""
    rng = np.random.default_rng(1)
    n, h = 300, 6
    df = pd.DataFrame({"origin": range(n), "h": h, 0.1: -1.0, 0.9: 1.0, "y": rng.normal(0, 1.5, n)})
    cal = {h: np.abs(rng.normal(0, 1, 200))}
    base = conformal.aci_intervals(df, cal)
    k = 200  # change outcomes from origin k on; intervals up to k + h must not move
    df2 = df.copy()
    df2.loc[k:, "y"] += 50.0
    moved = conformal.aci_intervals(df2, cal)
    np.testing.assert_allclose(base.loc[: k + h - 1, "aci_lo"], moved.loc[: k + h - 1, "aci_lo"])
    assert not np.allclose(base.loc[k + h :, "aci_lo"], moved.loc[k + h :, "aci_lo"])
