"""Score stored forecasts against realized actuals, check interval coverage and one
feature's drift, and write results. Backfill-safe: re-running for an issue_time
whose actual has since been revised just replaces that row (same upsert discipline
as efs.ingest.cache and efs.predict.store), which is what "ERCOT data gets revised,
the evaluate job must be idempotent" (README) requires.
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import polars as pl

from efs.config import DRIFT_PSI_ALERT_THRESHOLD, DUCKDB_PATH
from efs.evaluate.metrics import mean_pinball_loss, population_stability_index
from efs.ingest import cache
from efs.predict.store import read_forecasts

logger = logging.getLogger(__name__)

EVALUATION_TABLE = "evaluation_results"


def _actuals() -> pl.DataFrame:
    dam = cache.read("dam_spp")
    if dam is None:
        raise FileNotFoundError("dam_spp not in raw cache -- run `efs ingest ercot` first")
    return dam.select(["Interval Start", "SPP"]).rename(
        {"Interval Start": "target_hour", "SPP": "actual_price"}
    )


def score_forecasts() -> pl.DataFrame:
    """Score every stored forecast whose target_hour has settled. One row per
    (issue_time, target_hour, model_name, model_version): mean pinball loss across
    quantiles and whether the 90% interval [q0.05, q0.95] covered the actual."""
    forecasts = read_forecasts()
    actuals = _actuals()

    dt_us = pl.Datetime("us", "UTC")
    forecasts = forecasts.with_columns(pl.col("target_hour").cast(dt_us))
    actuals = actuals.with_columns(pl.col("target_hour").cast(dt_us))

    joined = forecasts.join(actuals, on="target_hour", how="inner")
    if joined.shape[0] == 0:
        return pl.DataFrame(
            schema={
                "issue_time": pl.Datetime("us", "UTC"),
                "target_hour": pl.Datetime("us", "UTC"),
                "model_name": pl.Utf8,
                "model_version": pl.Utf8,
                "actual_price": pl.Float64,
                "mean_pinball_loss": pl.Float64,
                "interval_covered": pl.Boolean,
                "q_low": pl.Float64,
                "q_high": pl.Float64,
            }
        )

    group_keys = ["issue_time", "target_hour", "model_name", "model_version"]
    rows = []
    for key, group in joined.group_by(group_keys, maintain_order=True):
        y_true = group["actual_price"][0]
        preds_by_quantile = dict(
            zip(group["quantile"].to_list(), group["predicted_price"].to_list(), strict=True)
        )
        loss = mean_pinball_loss(
            np.array([y_true]), {q: np.array([v]) for q, v in preds_by_quantile.items()}
        )
        q_low = preds_by_quantile[min(preds_by_quantile)]
        q_high = preds_by_quantile[max(preds_by_quantile)]
        rows.append(
            {
                "issue_time": key[0],
                "target_hour": key[1],
                "model_name": key[2],
                "model_version": key[3],
                "actual_price": y_true,
                "mean_pinball_loss": loss,
                "interval_covered": q_low <= y_true <= q_high,
                "q_low": q_low,
                "q_high": q_high,
            }
        )
    return pl.DataFrame(rows)


def summarize(scored: pl.DataFrame) -> pl.DataFrame:
    """Per-model rollup: this is the table the README promises -- model and
    seasonal-naive, side by side, on the exact same rows."""
    if scored.shape[0] == 0:
        return scored
    return scored.group_by(["model_name", "model_version"]).agg(
        pl.col("mean_pinball_loss").mean().alias("avg_pinball_loss"),
        pl.col("interval_covered").mean().alias("interval_coverage"),
        pl.len().alias("n"),
    )


def write_evaluation_results(scored: pl.DataFrame) -> None:
    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DUCKDB_PATH))
    try:
        con.register("_incoming", scored.to_arrow())
        con.execute(
            f"CREATE TABLE IF NOT EXISTS {EVALUATION_TABLE} AS SELECT * FROM _incoming LIMIT 0"
        )
        issue_times = scored["issue_time"].unique().to_list()
        if issue_times:
            con.execute(
                f"DELETE FROM {EVALUATION_TABLE} WHERE issue_time IN "
                f"({','.join(['?'] * len(issue_times))})",
                issue_times,
            )
            con.execute(f"INSERT INTO {EVALUATION_TABLE} SELECT * FROM _incoming")
    finally:
        con.close()


def check_drift(feature_col: str = "load_forecast", min_rows: int = 20) -> dict:
    """PSI drift check on one feature, split into a reference (earlier) and current
    (later) half of whatever non-null history currently exists. Deliberately a
    half-vs-half split of available data rather than fixed day-count windows: given
    the ~7-9 day retention limit documented in docs/status.md, a fixed "14 days ago
    vs last 7 days" window would have no reference data at all right now. This way
    the check runs meaningfully from day one and grows more precise as more history
    accumulates, rather than being unable to run at all until enough time has
    passed."""
    from efs.features.store import read_feature_table

    features = read_feature_table()
    values = (
        features.filter(pl.col(feature_col).is_not_null())
        .select(["issue_time", feature_col])
        .sort("issue_time")
    )
    n = values.shape[0]
    if n < min_rows:
        logger.info(
            "Drift check skipped for %s: only %d non-null rows available (need >= %d)",
            feature_col,
            n,
            min_rows,
        )
        return {"feature": feature_col, "psi": None, "breach": False, "skipped": True, "n": n}

    midpoint = n // 2
    reference = values[feature_col][:midpoint].to_numpy()
    current = values[feature_col][midpoint:].to_numpy()
    psi = population_stability_index(reference, current)
    breach = psi > DRIFT_PSI_ALERT_THRESHOLD

    if breach:
        logger.warning(
            "DRIFT ALERT: %s PSI=%.3f exceeds threshold %.2f (reference n=%d, current n=%d)",
            feature_col,
            psi,
            DRIFT_PSI_ALERT_THRESHOLD,
            len(reference),
            len(current),
        )
    else:
        logger.info(
            "Drift check OK: %s PSI=%.3f (threshold %.2f, reference n=%d, current n=%d)",
            feature_col,
            psi,
            DRIFT_PSI_ALERT_THRESHOLD,
            len(reference),
            len(current),
        )
    return {"feature": feature_col, "psi": psi, "breach": breach, "skipped": False, "n": n}


def run_evaluate() -> dict:
    """The full evaluate pass: score every settled forecast, write results, summarize
    per model, and run the drift check. Returns everything the CLI prints."""
    scored = score_forecasts()
    write_evaluation_results(scored)
    summary = summarize(scored)
    drift = check_drift()
    return {"scored": scored, "summary": summary, "drift": drift}
