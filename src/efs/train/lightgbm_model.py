"""Train one LightGBM quantile regressor per quantile in config.QUANTILES, log the
run to MLflow, register the bundle as a single logical model, and run the
champion-vs-baseline promotion check.

Deliberately lite (M2 scope): fixed hyperparameters, one time-based holdout split,
no hyperparameter search, no walk-forward backtesting. The point of this milestone
is to get a real train -> predict -> evaluate loop running live, not to produce a
tuned model -- see docs/status.md "Key discovery this milestone" for why. Deepening
the modeling itself is explicit M3 scope.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import polars as pl
from mlflow import MlflowClient
from mlflow.pyfunc import PythonModel, PythonModelContext

from efs.config import (
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    QUANTILES,
    REGISTERED_MODEL_NAME,
    TRAIN_HOLDOUT_DAYS,
)
from efs.evaluate.metrics import mean_pinball_loss
from efs.features.v1 import FEATURE_COLUMNS, FEATURE_VERSION, LABEL_COLUMN
from efs.registry.promote import promote_if_better
from efs.train.baselines import score_baselines

logger = logging.getLogger(__name__)

LGB_PARAMS = {
    "objective": "quantile",
    "metric": "quantile",
    "verbosity": -1,
    "num_leaves": 15,
    "min_data_in_leaf": 20,
    "learning_rate": 0.05,
}
NUM_BOOST_ROUND = 200


class QuantileEnsemble(PythonModel):
    """Bundles one LightGBM booster per quantile so MLflow's registry can version
    and alias them as a single logical model -- matching the Forecaster interface's
    `predict_quantiles` contract of one prediction per quantile per row, rather than
    5 independently-versioned MLflow models with no shared lifecycle."""

    def load_context(self, context: PythonModelContext) -> None:
        self.boosters = {
            q: lgb.Booster(model_file=context.artifacts[f"q{q}"]) for q in QUANTILES
        }

    def predict(
        self,
        context: PythonModelContext,
        model_input: pd.DataFrame,
        params: dict | None = None,
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {str(q): booster.predict(model_input) for q, booster in self.boosters.items()}
        )


def _prepare_xy(df: pl.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    pdf = df.select([*FEATURE_COLUMNS, LABEL_COLUMN]).to_pandas()
    # LightGBM treats NaN as "missing" and learns an optimal default split direction
    # for it -- exactly the behavior we want given most vintage-aware features are
    # null outside their ~1 week retention window (see docs/status.md). Booleans
    # need to be numeric for the native Dataset API.
    for col in ("is_weekend", "is_holiday"):
        pdf[col] = pdf[col].astype("int8")
    return pdf[FEATURE_COLUMNS], pdf[LABEL_COLUMN]


def time_split(
    features: pl.DataFrame, holdout_days: int = TRAIN_HOLDOUT_DAYS
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Time-based train/holdout split on labeled rows only -- a random split would
    leak future price levels into training via day-to-day autocorrelated features."""
    labeled = features.filter(pl.col(LABEL_COLUMN).is_not_null())
    cutoff = labeled["issue_time"].max() - pl.duration(days=holdout_days)
    train = labeled.filter(pl.col("issue_time") <= cutoff)
    test = labeled.filter(pl.col("issue_time") > cutoff)
    return train, test


def train_and_log(features: pl.DataFrame, holdout_days: int = TRAIN_HOLDOUT_DAYS) -> dict:
    """Train, log to MLflow, register, and run the promotion check. Returns a
    summary dict (run_id, version, promoted, metrics) for the CLI to print."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    train_df, test_df = time_split(features, holdout_days)
    if train_df.shape[0] == 0 or test_df.shape[0] == 0:
        raise ValueError(
            f"Time split produced an empty train ({train_df.shape[0]} rows) or "
            f"test ({test_df.shape[0]} rows) set -- need more labeled history than "
            f"holdout_days={holdout_days} covers."
        )

    x_train, y_train = _prepare_xy(train_df)
    x_test, y_test = _prepare_xy(test_df)

    baseline_scores = score_baselines(features)

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "feature_version": FEATURE_VERSION,
                "quantiles": list(QUANTILES),
                "holdout_days": holdout_days,
                "n_train": x_train.shape[0],
                "n_test": x_test.shape[0],
                **{f"lgb_{k}": v for k, v in LGB_PARAMS.items()},
                "num_boost_round": NUM_BOOST_ROUND,
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            artifacts: dict[str, str] = {}
            test_preds: dict[float, np.ndarray] = {}
            for q in QUANTILES:
                train_set = lgb.Dataset(x_train, label=y_train)
                booster = lgb.train(
                    {**LGB_PARAMS, "alpha": q}, train_set, num_boost_round=NUM_BOOST_ROUND
                )
                model_path = Path(tmpdir) / f"q{q}.txt"
                booster.save_model(str(model_path))
                artifacts[f"q{q}"] = str(model_path)
                test_preds[q] = np.asarray(booster.predict(x_test))

            model_loss = mean_pinball_loss(y_test.to_numpy(), test_preds)

            for name, scores in baseline_scores.items():
                mlflow.log_metric(f"baseline_{name}_pinball_loss", scores["mean_pinball_loss"])
            mlflow.log_metric("model_pinball_loss_holdout", model_loss)

            best_baseline_name = min(
                baseline_scores, key=lambda n: baseline_scores[n]["mean_pinball_loss"]
            )
            best_baseline_loss = baseline_scores[best_baseline_name]["mean_pinball_loss"]
            mlflow.log_metric("best_baseline_pinball_loss", best_baseline_loss)
            mlflow.log_param("best_baseline_name", best_baseline_name)

            model_info = mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=QuantileEnsemble(),
                artifacts=artifacts,
                registered_model_name=REGISTERED_MODEL_NAME,
            )

        client = MlflowClient()
        version = model_info.registered_model_version
        promoted = promote_if_better(
            client,
            REGISTERED_MODEL_NAME,
            version,
            model_loss,
            best_baseline_name,
            best_baseline_loss,
        )
        mlflow.set_tag("promoted_to_champion", str(promoted))

        return {
            "run_id": run.info.run_id,
            "version": version,
            "promoted": promoted,
            "model_pinball_loss_holdout": model_loss,
            "baseline_scores": baseline_scores,
            "best_baseline_name": best_baseline_name,
        }
