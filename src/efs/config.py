"""Static configuration: hub, weather stations, timing conventions.

Not a settings framework — this is a small, fixed set of constants that define the
service's scope (one hub, four weather stations, two targets). Change these to
retarget the service, e.g. to a different hub.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_FEATURES = REPO_ROOT / "data" / "features"
DUCKDB_PATH = REPO_ROOT / "data" / "efs.duckdb"

MARKET_TZ = ZoneInfo("America/Chicago")

HUB = "HB_NORTH"

# Forecast issue time for the DAM target: 06:00 America/Chicago, well before the
# 10:00am CT DAM bid deadline, so the forecast is actionable for bidding rather than
# purely descriptive after the auction has already cleared.
DAM_ISSUE_HOUR_LOCAL = 6
DAM_FORECAST_HORIZON_HOURS = 24

RT_FORECAST_HORIZON_STEPS = 16  # 4h at 15-min resolution

QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)

FEATURE_VERSION = "v1"

# SQLite, not the plain filesystem store: MLflow's file-store backend is in
# maintenance mode and doesn't support the model registry APIs (aliasing, etc.)
# this service relies on. Still fully local -- one file, no server to run.
MLFLOW_TRACKING_URI = f"sqlite:///{REPO_ROOT / 'mlruns.db'}"
MLFLOW_EXPERIMENT = "efs-dam-price"
REGISTERED_MODEL_NAME = "efs-dam-price-lightgbm"

# Holdout window for the train/test split and the champion-vs-baseline comparison.
# Time-based, not random -- this is a time series, and a random split would leak
# future price levels into the training set via features that are highly
# autocorrelated day to day.
TRAIN_HOLDOUT_DAYS = 45

# PSI drift threshold: below this, no action; the evaluate loop logs a structured
# alert above it. 0.25 is the conventional "significant shift" cutoff.
DRIFT_PSI_ALERT_THRESHOLD = 0.25


@dataclass(frozen=True)
class WeatherStation:
    code: str
    name: str
    latitude: float
    longitude: float


WEATHER_STATIONS: tuple[WeatherStation, ...] = (
    WeatherStation("IAH", "Houston", 29.9902, -95.3368),
    WeatherStation("DFW", "Dallas", 32.8998, -97.0403),
    WeatherStation("AUS", "Austin", 30.1975, -97.6664),
    WeatherStation("SAT", "San Antonio", 29.5337, -98.4698),
)

# Rough population-weighting across the 4 stations for a single system-wide temperature
# signal. Not census-exact -- a coarse proxy good enough to capture "is it a
# heat-wave/cold-snap day across the load centers", which is what feature 11/12/13
# need it for.
WEATHER_STATION_WEIGHTS: dict[str, float] = {
    "IAH": 0.35,
    "DFW": 0.35,
    "AUS": 0.15,
    "SAT": 0.15,
}

WEATHER_HOURLY_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "apparent_temperature",
    "wind_speed_10m",
    "wind_speed_100m",
    "cloud_cover",
    "shortwave_radiation",
    "precipitation",
)
