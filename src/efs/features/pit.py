"""The point-in-time join primitive every feature in v1 is built on.

`latest_vintage_asof` answers: "for target hour H, what was the most recently
published value as of issue time T?" It never looks at a vintage published after T,
which is the entire point-in-time correctness guarantee this service rests on.
"""

from __future__ import annotations

import warnings

import polars as pl


def latest_vintage_asof(
    issue_frame: pl.DataFrame,
    vintage_df: pl.DataFrame,
    value_cols: list[str],
    issue_col: str = "issue_time",
    target_col: str = "target_hour",
    interval_col: str = "Interval Start",
    publish_col: str = "Publish Time",
) -> pl.DataFrame:
    """For each (issue_time, target_hour) row in `issue_frame`, attach the values from
    `vintage_df` published at or before `issue_time` for that `target_hour`, using the
    single most recent such vintage. Rows with no qualifying vintage (nothing was
    published yet) get nulls, not an error — that's a real "feature not yet
    available" state, not a bug.

    `vintage_df` must have `interval_col` (what hour the value is *about*) and
    `publish_col` (when that value became known), plus `value_cols`.
    """
    # Raw sources round-trip through pandas (ns precision) or get built directly in
    # polars (us precision) depending on which ingest path produced them.
    # `join_asof`/`by` require matching dtypes, so normalize both sides to us before
    # comparing -- otherwise this raises a SchemaError instead of silently misjoining,
    # but it's still worth fixing here once rather than at every call site.
    dt_us = pl.Datetime("us", "UTC")
    left = issue_frame.with_columns(
        pl.col(issue_col).cast(dt_us), pl.col(target_col).cast(dt_us)
    ).sort([target_col, issue_col])
    right = (
        vintage_df.select([interval_col, publish_col, *value_cols])
        .with_columns(pl.col(interval_col).cast(dt_us), pl.col(publish_col).cast(dt_us))
        .sort([interval_col, publish_col])
    )
    # left/right are explicitly sorted immediately above; polars just can't verify
    # that itself when a `by` group is present, so it warns unconditionally. Silenced
    # deliberately, not blanket-suppressed elsewhere: this is the one join in the
    # codebase where we've confirmed the warning is a false positive (see
    # tests/test_point_in_time.py) and it's a false positive on every call.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Sortedness of columns cannot be checked", category=UserWarning
        )
        joined = left.join_asof(
            right,
            left_on=issue_col,
            right_on=publish_col,
            by_left=target_col,
            by_right=interval_col,
            strategy="backward",
        )
    return joined.drop(publish_col)
