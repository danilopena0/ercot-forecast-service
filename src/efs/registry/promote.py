"""Champion/challenger promotion: a recorded, criteria-gated event tied to MLflow's
model registry, not a manual file copy or a judgment call buried in a training
script. See docs/architecture.md "Baselines are computed by the same machinery as
the model, not bolted on".
"""

from __future__ import annotations

import logging

from mlflow import MlflowClient

logger = logging.getLogger(__name__)

CHAMPION_ALIAS = "champion"


def promote_if_better(
    client: MlflowClient,
    registered_model_name: str,
    candidate_version: str,
    candidate_loss: float,
    baseline_name: str,
    baseline_loss: float,
) -> bool:
    """Sets `candidate_version` as the `champion` alias iff its mean pinball loss on
    the holdout beats `baseline_loss`. Returns whether it was promoted.

    This is the single, fixed promotion criterion the spec asks for ("a model only
    earns champion status by beating seasonal-naive on rolling pinball loss") --
    no accuracy floor, no secondary metrics, no comparison against a *previous*
    champion. That last point is a deliberate PoC-scope simplification: a later
    challenger could in principle be promoted even if it's worse than a still-live
    previous champion, as long as it still beats naive. True champion-vs-challenger
    comparison (not just challenger-vs-naive) is a natural M3 deepening item, not
    implemented here.

    If not promoted, no alias is touched -- `efs predict` falls back to computing
    the baseline directly when no `champion` alias exists yet, so "baseline stays
    champion" doesn't require a fake MLflow model version for the baseline itself.
    """
    if candidate_loss < baseline_loss:
        client.set_registered_model_alias(registered_model_name, CHAMPION_ALIAS, candidate_version)
        logger.info(
            "PROMOTED %s v%s to champion: pinball_loss=%.4f beats %s's %.4f",
            registered_model_name,
            candidate_version,
            candidate_loss,
            baseline_name,
            baseline_loss,
        )
        return True

    logger.info(
        "NOT PROMOTED: %s v%s pinball_loss=%.4f does not beat %s's %.4f -- "
        "baseline remains champion",
        registered_model_name,
        candidate_version,
        candidate_loss,
        baseline_name,
        baseline_loss,
    )
    return False
