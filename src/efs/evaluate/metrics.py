"""Scoring primitives shared by training (to pick a champion) and evaluation (to
score realized forecasts). Pure functions, no I/O -- everything here operates on
plain numpy arrays so the same code scores a training holdout, a batch of stored
forecasts, or a single day equally.
"""

from __future__ import annotations

import numpy as np


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Mean pinball (quantile) loss at a single quantile.

    This is the metric every comparison in this service is made on -- baselines,
    the trained model, and champion/challenger promotion all reduce to "lower
    average pinball loss across the quantile set wins." At quantile=0.5 this is
    exactly half of MAE, which is why a point-value baseline (see
    `efs.train.baselines`) can be scored fairly against a genuine quantile model:
    replicate the point value across every quantile and let this function do the
    same asymmetric-error accounting it would for a real quantile prediction.
    """
    error = y_true - y_pred
    return float(np.mean(np.maximum(quantile * error, (quantile - 1) * error)))


def mean_pinball_loss(y_true: np.ndarray, y_pred_by_quantile: dict[float, np.ndarray]) -> float:
    """Average pinball loss across a set of quantiles -- the single number used to
    decide champion vs. challenger."""
    losses = [pinball_loss(y_true, y_pred_by_quantile[q], q) for q in y_pred_by_quantile]
    return float(np.mean(losses))


def interval_coverage(y_true: np.ndarray, q_low: np.ndarray, q_high: np.ndarray) -> float:
    """Fraction of observations falling inside [q_low, q_high]. For a well-calibrated
    90% interval (quantiles 0.05/0.95) this should be close to 0.90 -- that's the
    entire point of checking it rather than assuming quantile regression is
    calibrated just because it ran."""
    inside = (y_true >= q_low) & (y_true <= q_high)
    return float(np.mean(inside))


def population_stability_index(
    reference: np.ndarray, current: np.ndarray, n_bins: int = 10
) -> float:
    """PSI between a reference distribution and a current one, using reference-data
    quantile bin edges. PSI < 0.1: no significant shift. 0.1-0.25: moderate shift,
    worth watching. > 0.25: significant shift, worth investigating. This is the drift
    check `efs evaluate` runs on `load_forecast` -- not because that feature is
    special, but because it's the one with enough live history to have a moving
    "current" window at all this early.
    """
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")

    edges = np.quantile(reference, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    if len(edges) < 2:
        return 0.0

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    # Laplace smoothing so an empty bin doesn't blow up the log ratio to +/-inf.
    ref_frac = (ref_counts + 1) / (ref_counts.sum() + len(ref_counts))
    cur_frac = (cur_counts + 1) / (cur_counts.sum() + len(cur_counts))

    return float(np.sum((cur_frac - ref_frac) * np.log(cur_frac / ref_frac)))
