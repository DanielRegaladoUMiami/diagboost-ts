"""Mathematical utilities for DiagBoostTS."""
import numpy as np
from typing import Optional

def fractional_diff_weights(d: float, threshold: float = 1e-5, max_k: int = 500) -> np.ndarray:
    """Compute fractional differencing weights using binomial expansion.

    w_0 = 1
    w_k = -w_{k-1} * (d - k + 1) / k  for k >= 1

    Truncate when |w_k| < threshold.
    """
    weights = [1.0]
    k = 1
    while k < max_k:
        w_k = -weights[-1] * (d - k + 1) / k
        if abs(w_k) < threshold:
            break
        weights.append(w_k)
        k += 1
    return np.array(weights)


def fractional_difference(y: np.ndarray, d: float, threshold: float = 1e-5) -> np.ndarray:
    """Apply fractional differencing to a series.

    ỹ_t = Σ_{k=0}^{K} w_k * y_{t-k}
    """
    weights = fractional_diff_weights(d, threshold)
    K = len(weights)
    n = len(y)

    result = np.full(n, np.nan)
    for t in range(K - 1, n):
        result[t] = np.dot(weights, y[t - K + 1:t + 1][::-1])

    return result


def inverse_fractional_difference(y_diff: np.ndarray, d: float,
                                   original_prefix: np.ndarray,
                                   threshold: float = 1e-5) -> np.ndarray:
    """Inverse fractional differencing to recover original scale.

    Uses iterative reconstruction.
    """
    weights = fractional_diff_weights(d, threshold)
    K = len(weights)
    n = len(y_diff)

    # Build full series: prefix + reconstructed
    full = np.concatenate([original_prefix, np.zeros(n)])
    prefix_len = len(original_prefix)

    for t in range(n):
        idx = prefix_len + t
        s = y_diff[t]
        for k in range(1, min(K, idx + 1)):
            s -= weights[k] * full[idx - k]
        full[idx] = s / weights[0]

    return full[prefix_len:]


def compute_mase(actual: np.ndarray, predicted: np.ndarray,
                  seasonal_period: int, training_series: np.ndarray) -> float:
    """Mean Absolute Scaled Error.

    MASE = MAE(forecast) / MAE(naive_seasonal)
    MASE < 1 means model beats naive seasonal forecast.
    """
    mae_model = np.mean(np.abs(actual - predicted))

    # Naive seasonal MAE from training data
    naive_errors = training_series[seasonal_period:] - training_series[:-seasonal_period]
    mae_naive = np.mean(np.abs(naive_errors))

    if mae_naive < 1e-10:
        return np.inf if mae_model > 1e-10 else 0.0

    return mae_model / mae_naive


def compute_rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return np.sqrt(np.mean((actual - predicted) ** 2))


def compute_mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Error."""
    return np.mean(np.abs(actual - predicted))


def compute_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Percentage Error. Handles zeros gracefully."""
    mask = np.abs(actual) > 1e-10
    if not mask.any():
        return np.inf
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100


def compute_smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    denominator = (np.abs(actual) + np.abs(predicted)) / 2
    mask = denominator > 1e-10
    if not mask.any():
        return 0.0
    return np.mean(np.abs(actual[mask] - predicted[mask]) / denominator[mask]) * 100


def pinball_loss(actual: np.ndarray, predicted: np.ndarray, tau: float) -> float:
    """Pinball (quantile) loss for quantile tau."""
    diff = actual - predicted
    return np.mean(np.where(diff >= 0, tau * diff, (tau - 1) * diff))
