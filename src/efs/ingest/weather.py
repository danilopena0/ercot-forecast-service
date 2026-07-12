"""Open-Meteo ingestion for the four weather-station features.

Two distinct endpoints, deliberately not interchangeable:

- `historical-forecast-api.open-meteo.com` returns the forecast *as it was actually
  issued* for a past date (vintage-preserving), not a reanalysis of what the weather
  turned out to be. This is what backfill must use, or training data would leak
  perfect hindsight weather into features that are supposed to represent an imperfect
  forecast available at issue time.
- `api.open-meteo.com/v1/forecast` returns the current best forecast, for live
  ingestion. There's no way to ask it "what did you think on date X" — that's what the
  historical-forecast endpoint is for.

Every row is tagged with `Publish Time` = the retrieval timestamp (live) or the
`Interval Start` minus a fixed 6h nominal vintage lag (historical backfill, since the
historical-forecast API doesn't expose an explicit issue timestamp per hour) so the
feature layer can apply the same as-of filtering it uses for ERCOT vintages.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import requests

from efs.config import WEATHER_HOURLY_VARIABLES, WEATHER_STATIONS
from efs.ingest import cache

LIVE_URL = "https://api.open-meteo.com/v1/forecast"
HISTORICAL_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

# Nominal lag between when a historical-forecast hourly value would have been
# available and its Interval Start, used only to backfill a Publish Time column for
# point-in-time joins (see module docstring).
_HISTORICAL_NOMINAL_VINTAGE_LAG = dt.timedelta(hours=6)


def _fetch(
    url: str, station_code: str, latitude: float, longitude: float, **params
) -> pl.DataFrame:
    resp = requests.get(
        url,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "hourly": ",".join(WEATHER_HOURLY_VARIABLES),
            "timezone": "UTC",
            **params,
        },
        timeout=30,
    )
    resp.raise_for_status()
    payload = resp.json()["hourly"]
    df = pl.DataFrame(payload)
    df = df.with_columns(
        pl.col("time")
        .str.to_datetime(time_unit="us")
        .dt.replace_time_zone("UTC")
        .alias("Interval Start"),
        pl.lit(station_code).alias("Station"),
    ).drop("time")
    return df


def fetch_historical(
    station_code: str, start_date: str, end_date: str
) -> pl.DataFrame:
    """Backfill vintage-preserving forecast history for one station."""
    station = next(s for s in WEATHER_STATIONS if s.code == station_code)
    df = _fetch(
        HISTORICAL_URL,
        station_code,
        station.latitude,
        station.longitude,
        start_date=start_date,
        end_date=end_date,
    )
    df = df.with_columns(
        (pl.col("Interval Start") - _HISTORICAL_NOMINAL_VINTAGE_LAG).alias("Publish Time")
    )
    return cache.write(f"weather_{station_code}", df, key_cols=["Interval Start", "Publish Time"])


def fetch_live(station_code: str, forecast_days: int = 7) -> pl.DataFrame:
    """Poll the live forecast endpoint for one station. Publish Time = retrieval time,
    since that's genuinely when this vintage became available."""
    station = next(s for s in WEATHER_STATIONS if s.code == station_code)
    retrieved_at = dt.datetime.now(dt.UTC)
    df = _fetch(
        LIVE_URL,
        station_code,
        station.latitude,
        station.longitude,
        forecast_days=forecast_days,
        past_days=1,
    )
    df = df.with_columns(pl.lit(retrieved_at).alias("Publish Time"))
    return cache.write(f"weather_{station_code}", df, key_cols=["Interval Start", "Publish Time"])


def fetch_all_stations_historical(start_date: str, end_date: str) -> dict[str, pl.DataFrame]:
    return {s.code: fetch_historical(s.code, start_date, end_date) for s in WEATHER_STATIONS}


def fetch_all_stations_live(forecast_days: int = 7) -> dict[str, pl.DataFrame]:
    return {s.code: fetch_live(s.code, forecast_days) for s in WEATHER_STATIONS}
