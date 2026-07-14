"""Baselines are first-class: seasonal-naive and persistence are scored through the
exact same pinball-loss machinery as the trained model, using columns that already
exist in the v1 feature table (`dam_price_lag_7d`, `dam_price_lag_1d`) -- no separate
baseline pipeline to keep in sync. See docs/architecture.md "Baselines are computed
by the same machinery as the model, not bolted on".
"""

from __future__ import annotations

import polars as pl

from efs.config import QUANTILES
from efs.evaluate.metrics import mean_pinball_loss
from efs.features.v1 import LABEL_COLUMN

BASELINE_COLUMNS = {
    "seasonal_naive": "dam_price_lag_7d",
    "persistence": "dam_price_lag_1d",
}


def score_baseline(features: pl.DataFrame, point_col: str) -> dict:
    """Score a point-value column as a degenerate quantile forecast: the same point
    value is used for every quantile in QUANTILES, and pinball loss accounts for the
    asymmetric cost at each one. This is what makes a point baseline comparable to a
    genuine quantile model on the same metric, rather than needing a separate
    point-forecast metric that can't be compared apples-to-apples."""
    df = features.select([point_col, LABEL_COLUMN]).drop_nulls()
    if df.shape[0] == 0:
        return {"n": 0, "mean_pinball_loss": float("nan")}
    y_true = df[LABEL_COLUMN].to_numpy()
    point = df[point_col].to_numpy()
    by_quantile = {q: point for q in QUANTILES}
    return {"n": df.shape[0], "mean_pinball_loss": mean_pinball_loss(y_true, by_quantile)}


def score_baselines(features: pl.DataFrame) -> dict[str, dict]:
    """Score every registered baseline. Returns {baseline_name: {n, mean_pinball_loss}}."""
    return {name: score_baseline(features, col) for name, col in BASELINE_COLUMNS.items()}
