import numpy as np
import pandas as pd
import pytest

from gridstress.features import prepare_hourly


def synthetic_hourly(days: int = 120, seed: int = 0) -> pd.DataFrame:
    """Demand driven by temperature and time of day, like the real grid, plus noise."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-06-01", periods=24 * days, freq="h", tz="UTC")
    hour = t.tz_convert("US/Central").hour.to_numpy()
    temp = 28 + 7 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 1, len(t))
    demand = (
        45_000
        + 900 * np.clip(temp - 18, 0, None)
        + 3_000 * np.sin((hour - 6) / 24 * 2 * np.pi)
        + rng.normal(0, 400, len(t))
    )
    grid = pd.DataFrame(
        {
            "time": t,
            "demand_mw": demand,
            "demand_forecast_mw": demand + rng.normal(0, 1200, len(t)),
            "wind_mw": rng.uniform(5_000, 20_000, len(t)),
            "solar_mw": np.clip(12_000 * np.sin((hour - 6) / 12 * np.pi), 0, None),
        }
    )
    wx = pd.DataFrame(
        {
            "temperature_2m_wavg": temp,
            "apparent_temperature_wavg": temp + 2,
            "relative_humidity_2m_wavg": 60.0,
            "cdd": np.clip(temp - 18.3, 0, None),
            "hdd": np.clip(18.3 - temp, 0, None),
            "wind100_west": rng.uniform(3, 12, len(t)),
            "solar_rad_mean": np.clip(800 * np.sin((hour - 6) / 12 * np.pi), 0, None),
            "temperature_2m_dallas": temp,
            "temperature_2m_houston": temp,
            "cloud_cover_houston": 30.0,
        },
        index=t,
    )
    return prepare_hourly(grid, wx)


@pytest.fixture(scope="session")
def hourly():
    return synthetic_hourly()
