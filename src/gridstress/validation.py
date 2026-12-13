"""Pandera data contracts. Bad or missing data stops the pipeline before it reaches storage."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

# ERCOT's all-time peak is ~85.5 GW (Aug 2023); 120 GW leaves room for growth while
# still catching unit errors (kW vs MW) and parser mistakes.
MW = Check.in_range(0, 120_000)

GRID_SCHEMA = DataFrameSchema(
    {
        "time": Column("datetime64[ns, UTC]", unique=True),
        "demand_mw": Column(float, [Check.in_range(15_000, 120_000)], nullable=True),
        "demand_forecast_mw": Column(float, [MW], nullable=True),
        "wind_mw": Column(float, [Check.in_range(-500, 50_000)], nullable=True),
        "solar_mw": Column(float, [Check.in_range(-500, 50_000)], nullable=True),
    },
    checks=[
        # at most 2% of demand values missing in a batch
        Check(lambda df: df["demand_mw"].isna().mean() <= 0.02, error="too many missing demand values"),
        Check(lambda df: df["time"].is_monotonic_increasing, error="time not sorted"),
    ],
    strict=False,
    coerce=True,
)

WEATHER_SCHEMA = DataFrameSchema(
    {
        "temperature_2m_wavg": Column(float, Check.in_range(-30, 50)),
        "relative_humidity_2m_wavg": Column(float, Check.in_range(0, 100), nullable=True),
        "wind100_west": Column(float, Check.in_range(0, 80), nullable=True),
        "solar_rad_mean": Column(float, Check.in_range(0, 1400), nullable=True),
    },
    index=pa.Index("datetime64[ns, UTC]", unique=True),
    checks=[Check(lambda df: df["temperature_2m_wavg"].isna().mean() <= 0.01)],
    strict=False,
    coerce=True,
)

CAPACITY_SCHEMA = DataFrameSchema(
    {
        "time": Column("datetime64[ns, UTC]"),
        "available_capacity_mw": Column(float, Check.in_range(20_000, 200_000), nullable=True),
        "ercot_load_forecast_mw": Column(float, MW, nullable=True),
    },
    strict=False,
    coerce=True,
)


def validate_grid(df: pd.DataFrame) -> pd.DataFrame:
    return GRID_SCHEMA.validate(df, lazy=True)


def validate_weather(df: pd.DataFrame) -> pd.DataFrame:
    return WEATHER_SCHEMA.validate(df, lazy=True)


def validate_capacity(df: pd.DataFrame) -> pd.DataFrame:
    return CAPACITY_SCHEMA.validate(df, lazy=True)
