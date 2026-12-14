"""Central configuration: paths, weather points, horizons and ERCOT stress thresholds."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("GRIDSTRESS_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.environ.get("GRIDSTRESS_DATA", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
CURATED_DIR = DATA_DIR / "curated"
ARTIFACT_DIR = Path(os.environ.get("GRIDSTRESS_ARTIFACTS", ROOT / "artifacts"))
REPORT_DIR = Path(os.environ.get("GRIDSTRESS_REPORTS", ROOT / "reports"))
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")

# Hugging Face dataset that holds the Parquet store (set by the user, never hard-coded secrets).
HF_DATASET_REPO = os.environ.get("HF_DATASET_REPO", "")

TZ = "US/Central"
HORIZONS = list(range(1, 25))  # forecast 1..24 hours ahead
QUANTILES = (0.1, 0.5, 0.9)
TRAIN_START = "2019-01-01"


@dataclass(frozen=True)
class WeatherPoint:
    name: str
    lat: float
    lon: float
    load_weight: float  # rough share of ERCOT load near this point (population based)


# Load centres carry the temperature signal; West Texas points carry wind/solar signal.
WEATHER_POINTS: tuple[WeatherPoint, ...] = (
    WeatherPoint("dallas", 32.78, -96.80, 0.32),
    WeatherPoint("houston", 29.76, -95.37, 0.30),
    WeatherPoint("austin", 30.27, -97.74, 0.12),
    WeatherPoint("san_antonio", 29.42, -98.49, 0.13),
    WeatherPoint("corpus_christi", 27.80, -97.40, 0.05),
    WeatherPoint("midland", 31.99, -102.08, 0.05),
    WeatherPoint("abilene", 32.45, -99.73, 0.03),
)

WEATHER_VARS = (
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "cloud_cover",
    "shortwave_radiation",
    "wind_speed_10m",
    "wind_speed_100m",
)

# ---------------------------------------------------------------------------
# ERCOT's own stress thresholds.
# Source: ERCOT, "Grid Conditions Notifications" (Dec 2025) and the EEA overview.
# Operating reserves here are ERCOT's Physical Responsive Capability (PRC).
#   EEA1: reserves < 2,500 MW and not expected to recover within 30 minutes
#   EEA2: reserves < 2,000 MW and not expected to recover within 30 minutes
#   EEA3: reserves < 1,500 MW (controlled outages may follow)
# ---------------------------------------------------------------------------
EEA_THRESHOLDS_MW = {"EEA1": 2500.0, "EEA2": 2000.0, "EEA3": 1500.0}

# ERCOT's public list of conservation requests ("Use of Energy Conservation", ERCOT 2024),
# restricted to the period our data covers. Feb 2021 (Winter Storm Uri) escalated to EEA3,
# Sep 6 2023 escalated to EEA2.
ERCOT_CONSERVATION_DAYS = (
    "2019-08-13",
    "2019-08-15",
    "2019-09-04",
    "2019-09-05",
    "2019-09-06",
    "2021-02-14",
    "2021-02-15",
    "2021-02-16",
    "2021-02-17",
    "2021-02-18",
    "2021-04-13",
    "2021-06-14",
    "2021-06-15",
    "2021-06-16",
    "2021-06-17",
    "2021-06-18",
    "2022-07-11",
    "2022-07-13",
    "2023-06-20",
    "2023-08-17",
    "2023-08-20",
    "2023-08-24",
    "2023-08-25",
    "2023-08-26",
    "2023-08-27",
    "2023-08-29",
    "2023-08-30",
    "2023-09-06",
    "2023-09-07",
    "2024-01-15",
    "2024-01-16",
)

# Named stress periods used for seasonal backtest folds.
# Rotating outages during Winter Storm Uri: served demand was cut by up to ~20 GW, so it is
# not what Texans actually wanted to use. These hours are kept out of training (and out of
# the lag inputs of nearby training rows) but stay in the Uri test window.
LOAD_SHED_PERIODS = [("2021-02-14 18:00", "2021-02-20 00:00")]  # UTC

STRESS_PERIODS = {
    "uri_freeze_2021": ("2021-02-08", "2021-02-22"),
    "elliott_freeze_2022": ("2022-12-19", "2022-12-28"),
    "heatwave_2023": ("2023-08-10", "2023-09-10"),
    "heather_freeze_2024": ("2024-01-10", "2024-01-20"),
}
