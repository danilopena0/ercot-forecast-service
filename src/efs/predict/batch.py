"""Batch prediction: score the next issue time's 24 target hours with whichever
model currently holds the `champion` alias, plus the seasonal-naive baseline --
always both, never just the champion. "Every evaluation table and dashboard panel
shows the model and seasonal-naive side by side" (README) applies just as much to
what gets stored as to what gets displayed; scoring only the champion would leave
`efs evaluate` with no baseline to compare against except by recomputing it
separately, which is exactly the kind of parallel-but-not-identical code path
docs/architecture.md warns against. Every forecast row carries the reproducibility
metadata the spec requires: model name/version, feature version, a feature snapshot
hash, and the issue timestamp.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging

import mlflow
import numpy as np
import pandas as pd
import polars as pl
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.pyfunc import PyFuncModel

from efs.config import MARKET_TZ, MLFLOW_TRACKING_URI, QUANTILES, REGISTERED_MODEL_NAME
from efs.features.v1 import FEATURE_COLUMNS, FEATURE_VERSION, build_feature_table
from efs.registry.promote import CHAMPION_ALIAS

logger = logging.getLogger(__name__)

BASELINE_MODEL_NAME = "seasonal_naive_baseline"
BASELINE_MODEL_VERSION = "n/a"


def _feature_row_hash(row: dict) -> str:
    """A stable hash of one row's feature values -- lets us later prove exactly what
    inputs produced a given forecast, per the spec's reproducibility requirement."""
    payload = "|".join(f"{col}={row.get(col)}" for col in sorted(FEATURE_COLUMNS))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _load_champion() -> tuple[str, str, PyFuncModel] | None:
    """Returns (model_name, model_version, pyfunc_model) for the current champion,
    or None if nothing has been promoted yet (no MLflow model has beaten baseline)."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    except MlflowException:
        return None
    model = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}")
    return REGISTERED_MODEL_NAME, mv.version, model


def _enforce_quantile_monotonicity(
    preds_by_quantile: dict[float, np.ndarray],
) -> dict[float, np.ndarray]:
    """Training one independent LightGBM model per quantile (see
    `lightgbm_model.QuantileEnsemble`) gives no joint guarantee that q0.5 >= q0.25,
    etc. -- "quantile crossing" is a well-known artifact of this approach, not a bug
    in any single model. Confirmed on real predictions: ~90% of hours had at least
    one crossing before this fix. Standard, honest correction: sort each row's
    predicted values ascending and reassign them to the quantile levels in order.
    This never changes the model, only enforces the mathematical requirement that
    quantiles must be non-decreasing -- a real per-quantile calibration fix belongs
    in M3 (deepen train + registry), not here."""
    quantiles = sorted(preds_by_quantile)
    stacked = np.stack([preds_by_quantile[q] for q in quantiles], axis=1)
    sorted_stacked = np.sort(stacked, axis=1)
    return {q: sorted_stacked[:, i] for i, q in enumerate(quantiles)}


def _prepare_x(feature_rows: pl.DataFrame) -> pd.DataFrame:
    pdf = feature_rows.select(FEATURE_COLUMNS).to_pandas()
    for col in ("is_weekend", "is_holiday"):
        pdf[col] = pdf[col].astype("int8")
    return pdf


def _rows_for_model(
    feature_rows: pl.DataFrame,
    model_name: str,
    model_version: str,
    preds_by_quantile: dict[float, np.ndarray],
    created_at: dt.datetime,
) -> list[dict]:
    rows = feature_rows.select(
        ["issue_time", "target_hour", "horizon_step", *FEATURE_COLUMNS]
    ).to_dicts()
    out_rows = []
    for i, row in enumerate(rows):
        snapshot_hash = _feature_row_hash(row)
        for q in QUANTILES:
            out_rows.append(
                {
                    "issue_time": row["issue_time"],
                    "target_hour": row["target_hour"],
                    "horizon_step": row["horizon_step"],
                    "quantile": q,
                    "predicted_price": float(preds_by_quantile[q][i]),
                    "model_name": model_name,
                    "model_version": str(model_version),
                    "feature_version": FEATURE_VERSION,
                    "feature_snapshot_hash": snapshot_hash,
                    "created_at": created_at,
                }
            )
    return out_rows


def predict_for_issue_date(issue_date: str) -> pl.DataFrame:
    """Build the feature row(s) for `issue_date`'s 06:00-local issue time and score
    them with both the seasonal-naive baseline (always) and the current champion
    (if one has been promoted). Returns a long-format frame: one row per
    (target_hour, quantile, model_name)."""
    feature_rows = build_feature_table(issue_date, issue_date)
    if feature_rows.shape[0] == 0:
        raise ValueError(f"No issue frame rows built for issue_date={issue_date}")

    created_at = dt.datetime.now(dt.UTC)
    out_rows: list[dict] = []

    baseline_point = feature_rows["dam_price_lag_7d"].to_numpy()
    baseline_preds = {q: baseline_point for q in QUANTILES}
    out_rows += _rows_for_model(
        feature_rows, BASELINE_MODEL_NAME, BASELINE_MODEL_VERSION, baseline_preds, created_at
    )
    logger.info("Scored %s (always computed as the evaluation baseline)", BASELINE_MODEL_NAME)

    champion = _load_champion()
    if champion is not None:
        model_name, model_version, model = champion
        x = _prepare_x(feature_rows)
        preds = pd.DataFrame(model.predict(x))  # columns are str(quantile)
        preds_by_quantile = {q: preds[str(q)].to_numpy() for q in QUANTILES}
        preds_by_quantile = _enforce_quantile_monotonicity(preds_by_quantile)
        out_rows += _rows_for_model(
            feature_rows, model_name, model_version, preds_by_quantile, created_at
        )
        logger.info("Scored champion %s v%s", model_name, model_version)
    else:
        logger.info(
            "No champion promoted yet -- %s is the only forecast stored", BASELINE_MODEL_NAME
        )

    return pl.DataFrame(out_rows)


def predict_next_issue() -> pl.DataFrame:
    """Predict for the next upcoming issue time: today's date if we haven't passed
    the issue hour yet, otherwise tomorrow's."""
    from efs.config import DAM_ISSUE_HOUR_LOCAL

    now = dt.datetime.now(MARKET_TZ)
    if now.hour < DAM_ISSUE_HOUR_LOCAL:
        issue_date = now.date()
    else:
        issue_date = now.date() + dt.timedelta(days=1)
    return predict_for_issue_date(issue_date.isoformat())
