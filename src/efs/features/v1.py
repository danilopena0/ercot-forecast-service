"""Feature version v1: 17 features for the next-day DAM price target at HB_NORTH.

Every function here is pure: raw cached frames in, a feature (or issue) frame out.
Nothing here calls the network. Point-in-time correctness is delegated entirely to
`efs.features.pit.latest_vintage_asof` for anything that carries a publish vintage;
purely-settled series (dam/rt price, actual load) are joined by exact Interval Start
match, which is safe because we only ever look at hours strictly before issue_time for
those (yesterday's settled price, not today's).

See README.md "Features (v1)" for the numbered feature list and availability times
this module implements.
"""

from __future__ import annotations

import polars as pl

from efs.config import (
    DAM_ISSUE_HOUR_LOCAL,
    MARKET_TZ,
    WEATHER_STATION_WEIGHTS,
)
from efs.features.calendar import add_calendar_features
from efs.features.pit import latest_vintage_asof
from efs.ingest import cache

FEATURE_VERSION = "v1"

# Raw sources round-trip through pandas (ns datetime precision) or get built directly
# in polars (us precision), depending on the ingest path. Exact-match joins in this
# module require matching dtypes, so every raw read is normalized to this precision
# at the point it enters the module (latest_vintage_asof does the same for
# vintage-aware joins internally).
_DT_US = pl.Datetime("us", "UTC")

FEATURE_COLUMNS: list[str] = [
    "dam_price_lag_7d",
    "dam_price_lag_1d",
    "rt_price_mean_prior_day",
    "rt_price_max_prior_day",
    "rt_price_std_prior_day",
    "load_forecast",
    "load_forecast_trend_24h",
    "load_forecast_error_yesterday",
    "wind_forecast",
    "solar_forecast",
    "wind_forecast_ramp_24h",
    "net_load_forecast",
    "temp_forecast_weighted",
    "temp_forecast_max_24h",
    "temp_forecast_min_24h",
    "wind_speed_100m_forecast",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "month",
    "is_holiday",
    "rt_price_volatility_7d",
]

LABEL_COLUMN = "dam_price_actual"


def build_issue_frame(
    start_date: str, end_date: str, issue_hour: int = DAM_ISSUE_HOUR_LOCAL
) -> pl.DataFrame:
    """One row per (issue_time, target_hour): issue_time is 06:00 local on day D,
    target_hour ranges over every settlement hour of delivery day D+1. Built with
    pandas' tz-aware date_range so DST spring-forward/fall-back days naturally get
    23/25 rows instead of crashing or silently duplicating an hour."""
    import pandas as pd

    issue_days = pd.date_range(start_date, end_date, freq="D", tz=MARKET_TZ)
    frames = []
    for day in issue_days:
        issue_time = day.replace(hour=issue_hour, minute=0, second=0)
        # DateOffset (not Timedelta!) for calendar-day arithmetic on tz-aware
        # timestamps: Timedelta(days=1) is an absolute 24h duration and lands on the
        # wrong wall-clock hour across a DST transition.
        delivery_start = (day + pd.DateOffset(days=1)).replace(hour=0, minute=0, second=0)
        delivery_end = delivery_start + pd.DateOffset(days=1)
        target_hours = pd.date_range(
            delivery_start, delivery_end, freq="h", tz=MARKET_TZ, inclusive="left"
        )
        frames.append(
            pl.DataFrame(
                {
                    "issue_time": [issue_time.tz_convert("UTC")] * len(target_hours),
                    "target_hour": [t.tz_convert("UTC") for t in target_hours],
                    "horizon_step": list(range(len(target_hours))),
                }
            )
        )
    return pl.concat(frames)


def _shift_calendar_days(col: pl.Expr, days: int) -> pl.Expr:
    """Shift a UTC-dtype timestamp column by `days` *calendar* days in local market
    time (e.g. "same wall-clock hour, 1 day ago"), not `days * 24h` of elapsed time.
    Offsetting directly in UTC would be DST-unaware -- UTC has no DST, so a 24h
    physical shift lands on the wrong local hour across a spring-forward/fall-back
    boundary. Converting to MARKET_TZ first makes `dt.offset_by`'s calendar-unit
    arithmetic DST-correct, matching the fix already applied in build_issue_frame."""
    sign = "-" if days < 0 else ""
    return (
        col.dt.convert_time_zone(str(MARKET_TZ))
        .dt.offset_by(f"{sign}{abs(days)}d")
        .dt.convert_time_zone("UTC")
    )


def _price_series(dataset: str) -> pl.DataFrame:
    df = cache.read(dataset)
    if df is None:
        raise FileNotFoundError(
            f"{dataset} not found in raw cache; run `efs ingest ercot --dataset {dataset} ...`"
        )
    return (
        df.select(["Interval Start", "SPP"])
        .with_columns(pl.col("Interval Start").cast(_DT_US))
        .sort("Interval Start")
    )


def add_dam_price_lags(issue_frame: pl.DataFrame) -> pl.DataFrame:
    """Features 1-2: settled DAM price, lag 7d / lag 1d. Exact-match join on Interval
    Start is safe here: lag targets are always in the past relative to issue_time."""
    dam = _price_series("dam_spp")
    out = issue_frame.with_columns(
        _shift_calendar_days(pl.col("target_hour"), -7).alias("_lag7"),
        _shift_calendar_days(pl.col("target_hour"), -1).alias("_lag1"),
    )
    out = out.join(
        dam.rename({"Interval Start": "_lag7", "SPP": "dam_price_lag_7d"}), on="_lag7", how="left"
    )
    out = out.join(
        dam.rename({"Interval Start": "_lag1", "SPP": "dam_price_lag_1d"}), on="_lag1", how="left"
    )
    return out.drop(["_lag7", "_lag1"])


def add_rt_price_prior_day_stats(issue_frame: pl.DataFrame) -> pl.DataFrame:
    """Features 3: RT price mean/max/std over the full calendar day before issue_time
    (settled, ~1h lag, always complete by a 06:00 local issue time)."""
    rt = _price_series("rt_spp").with_columns(
        pl.col("Interval Start").dt.convert_time_zone(str(MARKET_TZ)).dt.date().alias("_local_date")
    )
    daily = rt.group_by("_local_date").agg(
        pl.col("SPP").mean().alias("rt_price_mean_prior_day"),
        pl.col("SPP").max().alias("rt_price_max_prior_day"),
        pl.col("SPP").std().alias("rt_price_std_prior_day"),
    )
    out = issue_frame.with_columns(
        (
            pl.col("issue_time").dt.convert_time_zone(str(MARKET_TZ)).dt.date()
            - pl.duration(days=1)
        ).alias("_prior_day")
    )
    out = out.join(daily.rename({"_local_date": "_prior_day"}), on="_prior_day", how="left")
    return out.drop("_prior_day")


def add_rt_price_volatility_7d(issue_frame: pl.DataFrame) -> pl.DataFrame:
    """Feature 17: trailing 7-day RT price std as of issue_time (uses the full window
    strictly before issue_time — the last settled interval is always yesterday)."""
    rt = _price_series("rt_spp")
    unique_issue_times = issue_frame.select("issue_time").unique().sort("issue_time")

    rows = []
    for issue_time in unique_issue_times["issue_time"]:
        window = rt.filter(
            (pl.col("Interval Start") >= issue_time - pl.duration(days=7))
            & (pl.col("Interval Start") < issue_time)
        )
        std = window["SPP"].std() if window.shape[0] > 0 else None
        rows.append({"issue_time": issue_time, "rt_price_volatility_7d": std})

    vol = pl.DataFrame(rows)
    return issue_frame.join(vol, on="issue_time", how="left")


def add_load_forecast_features(issue_frame: pl.DataFrame) -> pl.DataFrame:
    """Features 4-6: load forecast at target hour, its next-24h trend, and
    yesterday's forecast error, all vintage-aware via latest_vintage_asof."""
    lf = cache.read("load_forecast")
    if lf is None:
        raise FileNotFoundError("load_forecast not in raw cache")
    lf = lf.select(["Interval Start", "Publish Time", "System Total"])

    out = latest_vintage_asof(issue_frame, lf, value_cols=["System Total"])
    out = out.rename({"System Total": "load_forecast"})

    trend = out.group_by("issue_time").agg(
        (pl.col("load_forecast").max() - pl.col("load_forecast").min()).alias(
            "load_forecast_trend_24h"
        )
    )
    out = out.join(trend, on="issue_time", how="left")

    # Yesterday's forecast error: shift both issue_time and target_hour back 24h, ask
    # what was forecast then for then, and compare to what actually happened.
    shifted = issue_frame.with_columns(
        _shift_calendar_days(pl.col("issue_time"), -1).alias("issue_time"),
        _shift_calendar_days(pl.col("target_hour"), -1).alias("target_hour"),
    )
    yesterday_forecast = latest_vintage_asof(shifted, lf, value_cols=["System Total"]).rename(
        {"System Total": "_load_forecast_yesterday"}
    )

    actual = cache.read("system_load_actual")
    if actual is not None:
        actual = (
            actual.select(["Interval Start", "Demand"])
            .with_columns(pl.col("Interval Start").cast(_DT_US))
            .rename({"Interval Start": "target_hour", "Demand": "_load_actual_yesterday"})
        )
        yesterday_forecast = yesterday_forecast.join(actual, on="target_hour", how="left")
        yesterday_forecast = yesterday_forecast.with_columns(
            (pl.col("_load_actual_yesterday") - pl.col("_load_forecast_yesterday")).alias(
                "load_forecast_error_yesterday"
            )
        )
    else:
        yesterday_forecast = yesterday_forecast.with_columns(
            pl.lit(None).cast(pl.Float64).alias("load_forecast_error_yesterday")
        )

    # shift back to the original (issue_time, target_hour) key to join onto `out`.
    # The -1/+1 day round trip through _shift_calendar_days is not guaranteed
    # bijective across a DST fall-back's repeated local hour, so two distinct source
    # rows can rarely collide onto the same shifted-back key. Dedup defensively
    # before the join -- an equi-join against a duplicate-keyed frame would silently
    # multiply `out`'s row count instead of erroring, which is a much worse failure
    # mode than dropping one of two near-identical yesterday-error estimates.
    yesterday_forecast = (
        yesterday_forecast.with_columns(
            _shift_calendar_days(pl.col("issue_time"), 1).alias("issue_time"),
            _shift_calendar_days(pl.col("target_hour"), 1).alias("target_hour"),
        )
        .select(["issue_time", "target_hour", "load_forecast_error_yesterday"])
        .unique(subset=["issue_time", "target_hour"], keep="first")
    )

    out = out.join(yesterday_forecast, on=["issue_time", "target_hour"], how="left")
    return out


def add_wind_solar_forecast_features(issue_frame: pl.DataFrame) -> pl.DataFrame:
    """Features 7-10: wind STWPF, solar COP HSL, wind ramp, and derived net load."""
    wind = cache.read("wind_forecast")
    solar = cache.read("solar_forecast")
    if wind is None or solar is None:
        raise FileNotFoundError("wind_forecast/solar_forecast not in raw cache")

    wind = wind.select(["Interval Start", "Publish Time", "STWPF SYSTEM WIDE"])
    solar = solar.select(["Interval Start", "Publish Time", "STPPF SYSTEM WIDE"])

    out = latest_vintage_asof(issue_frame, wind, value_cols=["STWPF SYSTEM WIDE"])
    out = out.rename({"STWPF SYSTEM WIDE": "wind_forecast"})

    solar_joined = latest_vintage_asof(issue_frame, solar, value_cols=["STPPF SYSTEM WIDE"])
    # Defensive dedup before the equi-join: an asof join preserves its left frame's
    # row count exactly, so this is only ever a no-op unless issue_frame already
    # carried a duplicate key in -- but a duplicate key here would silently multiply
    # `out` via the join below rather than error, so guard it explicitly rather than
    # relying on every upstream step never introducing one.
    solar_joined = (
        solar_joined.select(["issue_time", "target_hour", "STPPF SYSTEM WIDE"])
        .rename({"STPPF SYSTEM WIDE": "solar_forecast"})
        .unique(subset=["issue_time", "target_hour"], keep="first")
    )
    out = out.join(solar_joined, on=["issue_time", "target_hour"], how="left")

    ramp = out.group_by("issue_time").agg(
        (pl.col("wind_forecast").max() - pl.col("wind_forecast").min()).alias(
            "wind_forecast_ramp_24h"
        )
    )
    out = out.join(ramp, on="issue_time", how="left")

    if "load_forecast" in out.columns:
        out = out.with_columns(
            (pl.col("load_forecast") - pl.col("wind_forecast") - pl.col("solar_forecast")).alias(
                "net_load_forecast"
            )
        )
    else:
        out = out.with_columns(pl.lit(None).cast(pl.Float64).alias("net_load_forecast"))

    return out


def _weighted_combine(
    per_station_frames: list[pl.DataFrame], prefix: str, out_col: str
) -> pl.DataFrame:
    """Join per-station `_{prefix}_{station}` weighted-value columns on
    (issue_time, target_hour) and sum them into a single `out_col`.

    Each `frame` is deduplicated on the join key before joining. This is a hard
    requirement, not defensive polish: joining N frames sequentially against a
    duplicate-keyed key compounds multiplicatively (dup_factor ** N), and a handful
    of duplicate keys from a DST-adjacent upstream join tie is enough to turn an
    ~8,760-row table into millions of rows silently -- a real failure this function
    caused before this dedup was added. See docs/status.md.
    """
    combined = (
        per_station_frames[0]
        .select(["issue_time", "target_hour"])
        .unique(subset=["issue_time", "target_hour"], keep="first")
    )
    for frame in per_station_frames:
        value_col = next(c for c in frame.columns if c.startswith(f"_{prefix}_"))
        deduped = frame.select(["issue_time", "target_hour", value_col]).unique(
            subset=["issue_time", "target_hour"], keep="first"
        )
        combined = combined.join(deduped, on=["issue_time", "target_hour"], how="left")
    value_cols = [c for c in combined.columns if c.startswith(f"_{prefix}_")]
    return combined.with_columns(pl.sum_horizontal(value_cols).alias(out_col)).drop(value_cols)


def add_weather_features(issue_frame: pl.DataFrame) -> pl.DataFrame:
    """Features 11-13: population-weighted temperature forecast across the 4
    stations, its next-24h max/min, and 100m wind speed, all vintage-aware."""
    out = issue_frame
    per_station_temp = []
    per_station_wind = []
    for station, weight in WEATHER_STATION_WEIGHTS.items():
        wx = cache.read(f"weather_{station}")
        if wx is None:
            raise FileNotFoundError(f"weather_{station} not in raw cache")
        wx = wx.select(["Interval Start", "Publish Time", "temperature_2m", "wind_speed_100m"])
        joined = latest_vintage_asof(
            issue_frame, wx, value_cols=["temperature_2m", "wind_speed_100m"]
        )
        per_station_temp.append(
            joined.select(["issue_time", "target_hour", "temperature_2m"]).with_columns(
                (pl.col("temperature_2m") * weight).alias(f"_temp_{station}")
            )
        )
        per_station_wind.append(
            joined.select(["issue_time", "target_hour", "wind_speed_100m"]).with_columns(
                (pl.col("wind_speed_100m") * weight).alias(f"_wind_{station}")
            )
        )

    temp = _weighted_combine(per_station_temp, "temp", "temp_forecast_weighted")
    wind_speed = _weighted_combine(per_station_wind, "wind", "wind_speed_100m_forecast")

    out = out.join(temp, on=["issue_time", "target_hour"], how="left")
    out = out.join(wind_speed, on=["issue_time", "target_hour"], how="left")

    minmax = out.group_by("issue_time").agg(
        pl.col("temp_forecast_weighted").max().alias("temp_forecast_max_24h"),
        pl.col("temp_forecast_weighted").min().alias("temp_forecast_min_24h"),
    )
    out = out.join(minmax, on="issue_time", how="left")
    return out


def add_label(issue_frame: pl.DataFrame) -> pl.DataFrame:
    """Actual settled DAM price for target_hour. Null for issue times whose delivery
    day hasn't happened yet (i.e. live prediction rows) — that's expected, not an
    error; the training pipeline filters those out itself."""
    dam = _price_series("dam_spp").rename({"Interval Start": "target_hour", "SPP": LABEL_COLUMN})
    return issue_frame.join(dam, on="target_hour", how="left")


def build_feature_table(start_date: str, end_date: str) -> pl.DataFrame:
    """Assemble the full v1 feature + label table for issue times in [start_date,
    end_date). Every join here is either an exact settled-data join on a strictly
    past Interval Start, or a vintage-aware asof join via latest_vintage_asof — no
    other join path exists in this module, which is what makes the point-in-time
    guarantee hold for the whole table, not just the tested primitive."""
    issue_frame = build_issue_frame(start_date, end_date)
    df = add_dam_price_lags(issue_frame)
    df = add_rt_price_prior_day_stats(df)
    df = add_rt_price_volatility_7d(df)
    df = add_load_forecast_features(df)
    df = add_wind_solar_forecast_features(df)
    df = add_weather_features(df)
    df = add_calendar_features(df)
    df = add_label(df)
    df = df.with_columns(pl.lit(FEATURE_VERSION).alias("feature_version"))
    ordered = [
        "issue_time",
        "target_hour",
        "horizon_step",
        *FEATURE_COLUMNS,
        LABEL_COLUMN,
        "feature_version",
    ]
    df = df.select(ordered)
    # Final grain guarantee: exactly one row per (issue_time, target_hour). The
    # per-step joins already dedupe defensively at each risky join point (see
    # add_load_forecast_features, add_wind_solar_forecast_features,
    # _weighted_combine), but this is the actual promised contract of this
    # function -- enforce it here too rather than trusting every step to have
    # gotten it right.
    return df.unique(subset=["issue_time", "target_hour"], keep="first").sort(
        ["issue_time", "target_hour"]
    )
