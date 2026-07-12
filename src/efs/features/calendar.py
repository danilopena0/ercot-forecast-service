"""Deterministic calendar features: no data source, no vintage, always available."""

from __future__ import annotations

import datetime as dt

import polars as pl


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> dt.date:
    """weekday: Monday=0 ... Sunday=6. n=1 for first, n=-1 for last."""
    if n > 0:
        d = dt.date(year, month, 1)
        offset = (weekday - d.weekday()) % 7
        d += dt.timedelta(days=offset + 7 * (n - 1))
        return d
    # last weekday of month
    if month == 12:
        d = dt.date(year + 1, 1, 1) - dt.timedelta(days=1)
    else:
        d = dt.date(year, month + 1, 1) - dt.timedelta(days=1)
    offset = (d.weekday() - weekday) % 7
    return d - dt.timedelta(days=offset)


def nerc_holidays(year: int) -> set[dt.date]:
    """The 6 NERC holidays observed by ERCOT market operations."""
    return {
        dt.date(year, 1, 1),  # New Year's Day
        _nth_weekday_of_month(year, 5, 0, -1),  # Memorial Day: last Monday in May
        dt.date(year, 7, 4),  # Independence Day
        _nth_weekday_of_month(year, 9, 0, 1),  # Labor Day: first Monday in September
        _nth_weekday_of_month(year, 11, 3, 4),  # Thanksgiving: 4th Thursday in November
        dt.date(year, 12, 25),  # Christmas Day
    }


def add_calendar_features(
    df: pl.DataFrame, target_col: str = "target_hour", tz: str = "America/Chicago"
) -> pl.DataFrame:
    """Adds hour_of_day, day_of_week, is_weekend, is_holiday, month — all derived from
    `target_col` in local market time, since that's the wall-clock time the market
    (and every human on the other side of a price spike) actually experiences."""
    local = pl.col(target_col).dt.convert_time_zone(tz)
    years = df.select(local.dt.year().unique()).to_series().to_list()
    holidays: set[dt.date] = set()
    for y in years:
        holidays |= nerc_holidays(y) | nerc_holidays(y - 1) | nerc_holidays(y + 1)
    holiday_list = sorted(holidays)

    return df.with_columns(
        local.dt.hour().alias("hour_of_day"),
        local.dt.weekday().alias("day_of_week"),  # 1=Monday .. 7=Sunday
        (local.dt.weekday() >= 6).alias("is_weekend"),
        local.dt.month().alias("month"),
        local.dt.date().is_in(holiday_list).alias("is_holiday"),
    )
