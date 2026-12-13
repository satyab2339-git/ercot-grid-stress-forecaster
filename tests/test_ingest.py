import numpy as np
import pandas as pd
import pandera.errors
import pytest

from gridstress import validation
from gridstress.cleaning import clean_grid
from gridstress.config import WEATHER_POINTS, WEATHER_VARS
from gridstress.ingest import eia930, weather

EIA_SAMPLE = """Balancing Authority,Data Date,Hour Number,Local Time at End of Hour,UTC Time at End of Hour,Demand Forecast (MW),Demand (MW),Net Generation (MW),Total Interchange (MW),Demand (MW) (Adjusted),Net Generation (MW) from Coal,Net Generation (MW) from Natural Gas,Net Generation (MW) from Nuclear,Net Generation (MW) from Solar,Net Generation (MW) from Wind,Net Generation (MW) from Solar (Adjusted),Net Generation (MW) from Wind (Adjusted)
ERCO,07/01/2024,1,07/01/2024 1:00:00 AM,07/01/2024 6:00:00 AM,"52,000","51,500","52,100",600,"51,600","8,000","25,000","5,000",0,"14,000",0,"14,100"
ERCO,07/01/2024,2,07/01/2024 2:00:00 AM,07/01/2024 7:00:00 AM,"50,000","49,900","50,200",300,"49,950","8,000","24,000","5,000",0,"13,000",0,"13,050"
CISO,07/01/2024,1,07/01/2024 1:00:00 AM,07/01/2024 8:00:00 AM,"30,000","29,000","28,000",0,"29,000",0,"10,000","2,000",0,"1,000",0,"1,000"
"""


def test_parse_balance_prefers_adjusted_and_filters_ba():
    df = eia930.parse_balance_csv(EIA_SAMPLE)
    assert len(df) == 2
    assert df["time"].iloc[0] == pd.Timestamp("2024-07-01 05:00", tz="UTC")  # start of hour
    assert df["demand_mw"].iloc[0] == 51_600  # adjusted wins
    assert df["wind_mw"].iloc[0] == 14_100
    assert df["demand_forecast_mw"].iloc[1] == 50_000


def _grid(n=200, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-07-01", periods=n, freq="h", tz="UTC")
    base = 50_000 + 10_000 * np.sin(np.arange(n) / 24 * 2 * np.pi)
    return pd.DataFrame(
        {
            "time": t,
            "demand_mw": base + rng.normal(0, 300, n),
            "demand_forecast_mw": base,
            "wind_mw": rng.uniform(5_000, 20_000, n),
            "solar_mw": rng.uniform(0, 15_000, n),
        }
    )


def test_cleaning_nulls_spikes_and_fills_gaps():
    g = _grid()
    g.loc[50, "demand_mw"] = 0.0  # implausible
    g.loc[80, "demand_mw"] *= 1.6  # spike
    g = g.drop(index=[100, 101])  # gap
    clean, stats = clean_grid(g)
    assert stats["demand_values_nulled"] >= 2
    assert clean["demand_mw"].isna().sum() == 0
    assert len(clean) == 200
    validation.validate_grid(clean)


def test_grid_contract_rejects_unit_errors():
    g = _grid()
    g["demand_mw"] = g["demand_mw"] * 1000  # kW instead of MW
    with pytest.raises(pandera.errors.SchemaErrors):
        validation.validate_grid(g)


def test_weather_wide_and_contract():
    t = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    rows = []
    for p in WEATHER_POINTS:
        f = pd.DataFrame({v: np.full(48, 10.0) for v in WEATHER_VARS})
        f["time"], f["point"] = t, p.name
        rows.append(f)
    wide = weather.to_wide(pd.concat(rows))
    assert {"temperature_2m_wavg", "cdd", "hdd", "wind100_west", "solar_rad_mean"} <= set(wide.columns)
    assert np.allclose(wide["temperature_2m_wavg"], 10.0)
    assert np.allclose(wide["hdd"], 8.3)
    validation.validate_weather(wide)


def test_eia_sums_split_wind_and_solar_columns():
    from gridstress.ingest import eia930

    csv = (
        "Balancing Authority,UTC Time at End of Hour,Demand (MW),Net Generation (MW) from Solar (Adjusted),"
        "Net Generation (MW) from Solar with Integrated Battery Storage,"
        "Net Generation (MW) from Solar without Integrated Battery Storage (Adjusted),"
        "Net Generation (MW) from Solar without Integrated Battery Storage,"
        "Net Generation (MW) from Wind without Integrated Battery Storage (Adjusted),"
        "Net Generation (MW) from Solar witho Integrated Battery Storage (Adjusted)\n"
        'ERCO,07/01/2025 1:00:00 AM,"50,000",,100,"1,000",999,"20,000",90\n'
        'ERCO,07/01/2025 2:00:00 AM,"51,000",700,,,,"21,000",\n'
    )
    out = eia930.parse_balance_csv(csv)
    assert out.solar_mw.tolist() == [1090.0, 700.0]  # one value per variant, adjusted preferred
    assert out.wind_mw.tolist() == [20000.0, 21000.0]
