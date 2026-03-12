"""Tests for power law fitting."""

import numpy as np
import pytest
from fit import fit_scaling_law, predict, power_law


def test_exact_power_law():
    """Fit should recover known parameters from exact data."""
    a_true, b_true, c_true = 5.0, 0.5, 1.0
    x = np.array([1e4, 5e4, 1e5, 5e5, 1e6])
    y = power_law(x, a_true, b_true, c_true)

    result = fit_scaling_law(x, y)
    assert abs(result["a"] - a_true) < 0.1
    assert abs(result["b"] - b_true) < 0.01
    assert abs(result["c"] - c_true) < 0.1
    assert result["r_squared"] > 0.999


def test_noisy_power_law():
    """Fit should still achieve high R^2 with moderate noise."""
    rng = np.random.default_rng(42)
    a_true, b_true, c_true = 10.0, 0.3, 2.0
    x = np.logspace(4, 7, 20)
    y_clean = power_law(x, a_true, b_true, c_true)
    noise = rng.normal(0, 0.02 * y_clean, size=len(x))
    y = y_clean + noise

    result = fit_scaling_law(x, y)
    assert result["r_squared"] > 0.9


def test_predict():
    """Predict should return values consistent with the fit."""
    a, b, c = 5.0, 0.5, 1.0
    x = np.array([1e4, 1e5, 1e6])
    y = power_law(x, a, b, c)

    result = fit_scaling_law(x, y)
    y_pred = predict(x, result)
    np.testing.assert_allclose(y_pred, y, rtol=1e-3)


def test_r_squared_perfect_fit():
    """R^2 should be 1.0 for a perfect fit."""
    x = np.array([1e3, 1e4, 1e5, 1e6])
    y = power_law(x, 3.0, 0.2, 0.5)
    result = fit_scaling_law(x, y)
    assert abs(result["r_squared"] - 1.0) < 1e-6


def test_r_squared_computation():
    """R^2 should be between 0 and 1 for reasonable data."""
    rng = np.random.default_rng(123)
    x = np.logspace(3, 6, 10)
    y = power_law(x, 8.0, 0.4, 1.5) + rng.normal(0, 0.1, size=10)
    result = fit_scaling_law(x, y)
    assert 0.0 <= result["r_squared"] <= 1.0
