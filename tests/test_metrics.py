import numpy as np

from efs.evaluate.metrics import (
    interval_coverage,
    mean_pinball_loss,
    pinball_loss,
    population_stability_index,
)


def test_pinball_loss_at_median_equals_half_mae():
    y_true = np.array([10.0, 20.0, 5.0])
    y_pred = np.array([8.0, 22.0, 5.0])
    mae = np.mean(np.abs(y_true - y_pred))
    assert pinball_loss(y_true, y_pred, 0.5) == mae / 2


def test_pinball_loss_penalizes_underprediction_more_at_high_quantile():
    y_true = np.array([10.0])
    under = np.array([8.0])  # under-predicts: true > pred
    over = np.array([12.0])  # over-predicts: true < pred
    # at q=0.9, underprediction should cost more than the symmetric-magnitude overprediction
    assert pinball_loss(y_true, under, 0.9) > pinball_loss(y_true, over, 0.9)


def test_pinball_loss_zero_for_perfect_prediction():
    y_true = np.array([1.0, 2.0, 3.0])
    assert pinball_loss(y_true, y_true, 0.5) == 0.0
    assert pinball_loss(y_true, y_true, 0.05) == 0.0
    assert pinball_loss(y_true, y_true, 0.95) == 0.0


def test_mean_pinball_loss_replicated_point_forecast_matches_single_quantile_case():
    y_true = np.array([10.0, 12.0])
    point = np.array([9.0, 13.0])
    # a baseline replicated across every quantile should average to the same thing
    # a single pinball_loss(0.5) call would give for that point forecast at q=0.5,
    # scaled by including the asymmetric tails -- just check it's a finite, sane value
    by_q = {q: point for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    result = mean_pinball_loss(y_true, by_q)
    assert result > 0
    assert result == np.mean([pinball_loss(y_true, point, q) for q in by_q])


def test_interval_coverage():
    y_true = np.array([5.0, 15.0, 25.0])
    q_low = np.array([0.0, 0.0, 0.0])
    q_high = np.array([10.0, 20.0, 20.0])  # last one excludes 25.0
    assert interval_coverage(y_true, q_low, q_high) == 2 / 3


def test_psi_near_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    data = rng.normal(size=2000)
    psi = population_stability_index(data, data)
    assert psi < 0.01


def test_psi_high_for_shifted_distribution():
    rng = np.random.default_rng(0)
    reference = rng.normal(loc=0, scale=1, size=2000)
    shifted = rng.normal(loc=5, scale=1, size=2000)
    psi = population_stability_index(reference, shifted)
    assert psi > 0.25
