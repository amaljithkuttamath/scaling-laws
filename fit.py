"""Power law fitting for scaling law analysis."""

import numpy as np
from scipy.optimize import curve_fit


def power_law(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """L(x) = a * x^(-b) + c"""
    return a * np.power(x, -b) + c


def fit_scaling_law(
    x: np.ndarray, y: np.ndarray
) -> dict:
    """Fit L(x) = a * x^(-b) + c to data.

    Args:
        x: Independent variable (parameter counts or token counts).
        y: Dependent variable (validation loss).

    Returns:
        Dict with keys: a, b, c, r_squared, params.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    # Initial guesses: a ~ range of y, b ~ 0.1, c ~ min(y)
    p0 = [max(y) - min(y), 0.1, min(y)]
    bounds = ([0, 0, 0], [np.inf, 2.0, np.inf])

    popt, _ = curve_fit(power_law, x, y, p0=p0, bounds=bounds, maxfev=10000)
    a, b, c = popt

    # R-squared
    y_pred = power_law(x, a, b, c)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {
        "a": float(a),
        "b": float(b),
        "c": float(c),
        "r_squared": float(r_squared),
        "params": popt,
    }


def predict(x: np.ndarray, fit_result: dict) -> np.ndarray:
    """Predict loss from a fit result."""
    return power_law(np.asarray(x, dtype=np.float64), *fit_result["params"])
