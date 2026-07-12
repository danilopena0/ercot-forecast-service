"""Incremental raw parquet cache.

Each dataset is stored as a single parquet file under data/raw/. Writes upsert by a
caller-supplied key: new rows are concatenated with any existing cache and
deduplicated on the key columns, keeping the newest row (by insertion order) for each
key. This is deliberately not partitioned or optimized — at this project's scale
(hourly-ish ERCOT/weather data over a handful of years) a single file per dataset is a
few MB at most.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from efs.config import DATA_RAW


def _path(dataset: str) -> Path:
    return Path(DATA_RAW) / f"{dataset}.parquet"


def read(dataset: str) -> pl.DataFrame | None:
    path = _path(dataset)
    if not path.exists():
        return None
    return pl.read_parquet(path)


def write(dataset: str, df: pl.DataFrame, key_cols: list[str]) -> pl.DataFrame:
    """Upsert `df` into the cache for `dataset`, deduped on `key_cols`. Returns the
    full cached frame after the write."""
    path = _path(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)

    existing = read(dataset)
    if existing is not None:
        combined = pl.concat([existing, df], how="diagonal_relaxed")
    else:
        combined = df

    combined = combined.unique(subset=key_cols, keep="last", maintain_order=False)
    combined = combined.sort(key_cols)
    combined.write_parquet(path)
    return combined
