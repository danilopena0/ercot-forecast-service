import numpy as np

from efs.predict.batch import _enforce_quantile_monotonicity


def test_enforce_quantile_monotonicity_fixes_crossing():
    # row 0: q0.5 (1.0) crosses below q0.25 (5.0) -- a real crossing observed from
    # independently-trained per-quantile LightGBM models
    preds_by_quantile = {
        0.05: np.array([0.0]),
        0.25: np.array([5.0]),
        0.5: np.array([1.0]),  # crosses below 0.25
        0.75: np.array([8.0]),
        0.95: np.array([10.0]),
    }
    fixed = _enforce_quantile_monotonicity(preds_by_quantile)
    values = [fixed[q][0] for q in sorted(fixed)]
    assert values == sorted(values), "quantile predictions must be non-decreasing after the fix"


def test_enforce_quantile_monotonicity_noop_when_already_sorted():
    preds_by_quantile = {
        0.05: np.array([1.0, 2.0]),
        0.25: np.array([2.0, 3.0]),
        0.5: np.array([3.0, 4.0]),
        0.75: np.array([4.0, 5.0]),
        0.95: np.array([5.0, 6.0]),
    }
    fixed = _enforce_quantile_monotonicity(preds_by_quantile)
    for q in preds_by_quantile:
        assert np.array_equal(fixed[q], preds_by_quantile[q])
