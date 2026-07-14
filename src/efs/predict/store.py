"""Forecast storage: one row per (issue_time, target_hour, quantile), with the
reproducibility metadata the spec requires (model version, feature version, feature
snapshot hash, issue timestamp) on every row.
"""

from __future__ import annotations

import duckdb
import polars as pl

from efs.config import DUCKDB_PATH

FORECASTS_TABLE = "forecasts"


def write_forecasts(df: pl.DataFrame) -> None:
    """Upsert forecasts for the issue_time(s) present in `df`. Re-running a
    prediction for an issue_time that's already stored replaces it cleanly (delete +
    insert), which is what makes this safe to re-run rather than silently
    duplicating rows."""
    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DUCKDB_PATH))
    try:
        con.register("_incoming", df.to_arrow())
        con.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {FORECASTS_TABLE} AS SELECT * FROM _incoming LIMIT 0
            """
        )
        issue_times = df["issue_time"].unique().to_list()
        con.execute(
            f"DELETE FROM {FORECASTS_TABLE} WHERE issue_time IN "
            f"({','.join(['?'] * len(issue_times))})",
            issue_times,
        )
        con.execute(f"INSERT INTO {FORECASTS_TABLE} SELECT * FROM _incoming")
    finally:
        con.close()


def read_forecasts() -> pl.DataFrame:
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    try:
        return con.execute(f"SELECT * FROM {FORECASTS_TABLE}").pl()
    finally:
        con.close()
