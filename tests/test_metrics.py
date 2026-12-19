import numpy as np
import pytest

from drift_monitor.metrics import (
    calculate_ks,
    calculate_psi,
    evaluate_feature_drift,
)


def test_identical_distributions_are_ok():
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=0.0, scale=1.0, size=500)
    cur = ref.copy()

    result = evaluate_feature_drift(ref, cur)
    assert result.psi == 0.0
    assert result.ks_statistic == 0.0
    assert result.ks_p_value == 1.0
    assert result.status == "OK"


def test_shifted_distribution_triggers_drift():
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=0.0, scale=1.0, size=500)
    cur = rng.normal(loc=1.5, scale=1.0, size=500)

    result = evaluate_feature_drift(ref, cur)
    assert result.psi > 0.25
    assert result.ks_p_value < 0.05
    assert result.status == "DRIFT"


def test_nan_values_are_ignored():
    ref = [1.0, 2.0, 3.0, 4.0, np.nan, 5.0]
    cur = [1.0, 2.0, 3.0, 4.0, 5.0, float("inf")]

    psi = calculate_psi(ref, cur, bins=3)
    stat, p_val = calculate_ks(ref, cur)
    assert psi == 0.0
    assert stat == 0.0
    assert p_val == 1.0


def test_constant_reference_same_current():
    ref = [10.0] * 20
    cur = [10.0] * 20
    assert calculate_psi(ref, cur) == 0.0


def test_constant_reference_different_current():
    ref = [10.0] * 20
    cur = [10.0] * 10 + [20.0] * 10
    assert calculate_psi(ref, cur) > 0.25


def test_invalid_small_sample_raises():
    with pytest.raises(ValueError):
        calculate_psi([1.0], [1.0, 2.0])
