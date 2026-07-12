"""ERCOT ingestion via gridstatus.Ercot's public MIS report scrapers.

Note: these are the public, unauthenticated report-download methods on
gridstatus.Ercot (get_spp, get_load_forecast, get_wind_actual_and_forecast_hourly,
etc.) — not the newer key-gated gridstatus.ercot_api module. No credentials needed.

Every fetch returns a polars DataFrame and is cached incrementally via
efs.ingest.cache. Datasets that carry a forecast vintage (load forecast, wind/solar
forecast) preserve the "Publish Time" column gridstatus attaches, since that's what
point-in-time feature joins key off of.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import pandas as pd
import polars as pl
from gridstatus import Ercot
from gridstatus.base import Markets

from efs.config import HUB
from efs.ingest import cache

logger = logging.getLogger(__name__)

_client = Ercot()


def _to_polars(df: pd.DataFrame) -> pl.DataFrame:
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            # normalize to UTC so parquet round-trips a single consistent dtype
            if df[col].dt.tz is None:
                df[col] = df[col].dt.tz_localize("UTC")
            else:
                df[col] = df[col].dt.tz_convert("UTC")
    return pl.from_pandas(df)


def fetch_dam_spp(date: str | pd.Timestamp, end: str | pd.Timestamp | None = None) -> pl.DataFrame:
    """Day-ahead settlement point price for HUB, hourly. Note: the underlying
    `get_spp` report only serves a rolling ~30-day window — use
    `fetch_dam_spp_year` for real historical backfill."""
    df = _client.get_spp(
        date=date,
        end=end,
        market=Markets.DAY_AHEAD_HOURLY,
        locations=[HUB],
        location_type="Trading Hub",
    )
    out = _to_polars(df)
    return cache.write("dam_spp", out, key_cols=["Interval Start", "Location"])


def fetch_rt_spp(date: str | pd.Timestamp, end: str | pd.Timestamp | None = None) -> pl.DataFrame:
    """Real-time settlement point price for HUB, 15-min. Same rolling-window caveat
    as `fetch_dam_spp` — use `fetch_rt_spp_year` for historical backfill."""
    df = _client.get_spp(
        date=date,
        end=end,
        market=Markets.REAL_TIME_15_MIN,
        locations=[HUB],
        location_type="Trading Hub",
    )
    out = _to_polars(df)
    return cache.write("rt_spp", out, key_cols=["Interval Start", "Location"])


def fetch_dam_spp_year(year: int) -> pl.DataFrame:
    """Full-year DAM SPP via ERCOT's archived annual report (one document per year,
    all hubs/zones) — the actual historical backfill path. `get_spp` above only
    serves the last ~30 days."""
    df = _client.get_dam_spp(year=year)
    df = df[df["Location"] == HUB]
    out = _to_polars(df)
    return cache.write("dam_spp", out, key_cols=["Interval Start", "Location"])


def fetch_rt_spp_year(year: int) -> pl.DataFrame:
    """Full-year RT SPP via ERCOT's archived annual report. See fetch_dam_spp_year.

    The current (still-being-appended-to) year's workbook has been observed to fail
    to parse inside gridstatus (`HourBeginning` column astype incompatible with
    modern pandas — a bug in gridstatus's `parse_doc`, not our code; the *finalized*
    prior-year workbook parses fine). Rather than vendor a patch for an upstream
    library, we fall back to the rolling ~30-day `get_spp` window for that year on
    failure — real annual-archive data whenever it's available, best-effort recent
    data for the in-progress year when it's not.
    """
    try:
        df = _client.get_rtm_spp(year=year)
        df = df[df["Location"] == HUB]
        out = _to_polars(df)
        return cache.write("rt_spp", out, key_cols=["Interval Start", "Location"])
    except Exception as exc:
        logger.warning(
            "get_rtm_spp(%s) failed (%s) -- likely the upstream gridstatus parsing "
            "bug on the in-progress annual workbook. Falling back to the rolling "
            "~30-day get_spp window for %s instead.",
            year,
            exc,
            year,
        )
        end = pd.Timestamp.now(tz="America/Chicago")
        start = max(
            pd.Timestamp(f"{year}-01-01", tz="America/Chicago"), end - pd.Timedelta(days=29)
        )
        return fetch_rt_spp(start, end)


def fetch_load_forecast(
    date: str | pd.Timestamp, end: str | pd.Timestamp | None = None
) -> pl.DataFrame:
    """Seven-day load forecast by weather zone. Vintage-aware: multiple rows per
    Interval Start, one per Publish Time."""
    from gridstatus.ercot import ERCOTSevenDayLoadForecastReport

    df = _client.get_load_forecast(
        date=date,
        end=end,
        forecast_type=ERCOTSevenDayLoadForecastReport.BY_WEATHER_ZONE,
    )
    out = _to_polars(df)
    return cache.write("load_forecast", out, key_cols=["Interval Start", "Publish Time"])


def fetch_wind_forecast(
    date: str | pd.Timestamp, end: str | pd.Timestamp | None = None
) -> pl.DataFrame:
    df = _client.get_wind_actual_and_forecast_hourly(date=date, end=end)  # type: ignore[arg-type]
    out = _to_polars(df)
    return cache.write("wind_forecast", out, key_cols=["Interval Start", "Publish Time"])


def fetch_solar_forecast(
    date: str | pd.Timestamp, end: str | pd.Timestamp | None = None
) -> pl.DataFrame:
    df = _client.get_solar_actual_and_forecast_hourly(date=date, end=end)  # type: ignore[arg-type]
    out = _to_polars(df)
    return cache.write("solar_forecast", out, key_cols=["Interval Start", "Publish Time"])


def fetch_system_load_actual(
    date: str | pd.Timestamp, end: str | pd.Timestamp | None = None
) -> pl.DataFrame:
    df = _client.get_system_wide_actual_load(date=date, end=end)
    out = _to_polars(df)
    return cache.write("system_load_actual", out, key_cols=["Interval Start"])


def fetch_fuel_mix(
    date: str | pd.Timestamp = "today", end: str | pd.Timestamp | None = None
) -> pl.DataFrame:
    """Live generation-mix snapshot. gridstatus only exposes today/yesterday/latest
    here (it's a JSON snapshot endpoint, not an archived report) — there is no
    historical backfill path for fuel mix. Used for live monitoring/dashboard
    context only, not as a trainable point-in-time feature. `end` is accepted (and
    ignored) only so this matches FETCHERS' uniform (date, end) calling convention.
    """
    del end
    df = _client.get_fuel_mix(date=date)
    out = _to_polars(df)
    key = "Time" if "Time" in out.columns else "Interval Start"
    return cache.write("fuel_mix", out, key_cols=[key])


def fetch_temperature_forecast(
    date: str | pd.Timestamp, end: str | pd.Timestamp | None = None
) -> pl.DataFrame:
    """ERCOT's own once-daily (5am CT) temperature forecast by weather zone. Used as
    a cross-check against Open-Meteo, not as a primary feature source."""
    df = _client.get_temperature_forecast_by_weather_zone(date=date, end=end)
    out = _to_polars(df)
    return cache.write(
        "ercot_temperature_forecast", out, key_cols=["Interval Start", "Publish Time"]
    )


FETCHERS: dict[str, Callable[..., pl.DataFrame]] = {
    "dam_spp": fetch_dam_spp,
    "rt_spp": fetch_rt_spp,
    "load_forecast": fetch_load_forecast,
    "wind_forecast": fetch_wind_forecast,
    "solar_forecast": fetch_solar_forecast,
    "system_load_actual": fetch_system_load_actual,
    "fuel_mix": fetch_fuel_mix,
    "ercot_temperature_forecast": fetch_temperature_forecast,
}
