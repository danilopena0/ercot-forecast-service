"""Materialize a feature table into DuckDB.

`CREATE OR REPLACE` on the whole table, keyed by feature_version, rather than a
row-level upsert: `build_feature_table` is a pure function of the raw cache, so
re-running it for the same date range is idempotent by construction (this is what
makes evaluation backfill-safe under ERCOT data revisions — just rebuild and
rescore). A row-level upsert would just be extra mechanism for the same result.
"""

from __future__ import annotations

import duckdb
import polars as pl

from efs.config import DUCKDB_PATH


def write_feature_table(df: pl.DataFrame, table_name: str = "features_v1") -> None:
    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DUCKDB_PATH))
    try:
        con.register("_incoming", df.to_arrow())
        con.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM _incoming")
    finally:
        con.close()


def read_feature_table(table_name: str = "features_v1") -> pl.DataFrame:
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    try:
        return con.execute(f"SELECT * FROM {table_name}").pl()
    finally:
        con.close()
