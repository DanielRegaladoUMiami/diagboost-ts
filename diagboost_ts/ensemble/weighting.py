"""Model weighting strategies for ensemble.

This module provides various methods for computing optimal model weights
in ensemble forecasts, including inverse RMSE weighting, horizon-specific
weighting, and stacking meta-learners.
"""

import numpy as np
from typing import Dict, Optional
import warnings


def inverse_rmse_weights(rmse_dict: Dict[str, float]) -> Dict[str, float]:
    """Compute weights inversely proportional to RMSE.

    Weight formula: w_i = (1/RMSE_i) / Σ(1/RMSE_j)

    This ensures models with lower error receive higher weights. All weights
    are non-negative and sum to 1.

    Args:
        rmse_dict: Dictionary mapping model names to RMSE values.
                  All values must be positive.

    Returns:
        Dictionary mapping model names to normalized weights in [0, 1]
        that sum to 1.

    Raises:
        ValueError: If rmse_dict is empty or contains non-positive values.

    Example:
        >>> rmses = {'model_a': 0.5, 'model_b': 1.0}
        >>> weights = inverse_rmse_weights(rmses)
        >>> print(weights)  # model_a gets 2/3, model_b gets 1/3
        {'model_a': 0.6666..., 'model_b': 0.3333...}
    """
    if not rmse_dict:
        raise ValueError("rmse_dict cannot be empty")

    # Check for non-positive values
    for model, rmse in rmse_dict.items():
        if rmse <= 0:
            raise ValueError(f"RMSE for {model} must be positive, got {rmse}")

    inv_rmse = {k: 1.0 / v for k, v in rmse_dict.items()}
    total = sum(inv_rmse.values())

    if total <= 0:
        raise ValueError("Total inverse RMSE is non-positive")

    return {k: v / total for k, v in inv_rmse.items()}


def horizon_specific_weights(
    rmse_by_horizon: Dict[int, Dict[str, float]]
) -> Dict[int, Dict[str, float]]:
    """Compute horizon-specific inverse RMSE weights.

    Different models may perform better at different forecast horizons.
    This function computes separate weights for each horizon, allowing
    the ensemble to adapt its composition across the prediction range.

    Args:
        rmse_by_horizon: Nested dictionary {horizon_step: {model_name: rmse}}.
                        Horizons indexed from 1.

    Returns:
        Nested dictionary {horizon_step: {model_name: weight}} with same
        structure. Weights for each horizon sum to 1.

    Raises:
        ValueError: If any RMSE is non-positive or dictionaries are empty.

    Example:
        >>> rmse_by_h = {1: {'m1': 0.5, 'm2': 1.0},
        ...              2: {'m1': 0.8, 'm2': 0.6}}
        >>> weights_by_h = horizon_specific_weights(rmse_by_h)
        >>> weights_by_h[1]  # At horizon 1, m1 is better
        {'m1': 0.666..., 'm2': 0.333...}
    """
    if not rmse_by_horizon:
        raise ValueError("rmse_by_horizon cannot be empty")

    weights = {}
    for h, rmses in rmse_by_horizon.items():
        try:
            weights[h] = inverse_rmse_weights(rmses)
        except ValueError as e:
            raise ValueError(f"Error processing horizon {h}: {str(e)}")

    return weights


def ensemble_predict(
    predictions: Dict[str, np.ndarray],
    weights: Dict[str, float]
) -> np.ndarray:
    """Combine predictions using model weights.

    Computes weighted average: y_ensemble = Σ w_i * y_i

    Args:
        predictions: Dictionary mapping model names to prediction arrays.
                    All arrays must have same shape.
        weights: Dictionary mapping model names to weights in [0, 1].
                Weights should sum to 1 (will not be renormalized).

    Returns:
        Ensemble prediction array with same shape as input predictions.

    Raises:
        ValueError: If predictions is empty or arrays have mismatched shapes.

    Example:
        >>> preds = {'m1': np.array([1.0, 2.0, 3.0]),
        ...          'm2': np.array([1.1, 1.9, 3.1])}
        >>> weights = {'m1': 0.6, 'm2': 0.4}
        >>> ensemble = ensemble_predict(preds, weights)
        >>> print(ensemble)  # [1.04, 1.96, 3.04]
    """
    if not predictions:
        raise ValueError("predictions cannot be empty")

    pred_arrays = list(predictions.values())
    if len(pred_arrays) == 0:
        raise ValueError("No predictions provided")

    # Validate shape consistency
    first_shape = pred_arrays[0].shape
    for model, pred in predictions.items():
        if pred.shape != first_shape:
            raise ValueError(
                f"Shape mismatch: {model} has shape {pred.shape}, "
                f"expected {first_shape}"
            )

    result = np.zeros_like(pred_arrays[0], dtype=float)

    for model, pred in predictions.items():
        w = weights.get(model, 0.0)
        result += w * np.asarray(pred, dtype=float)

    return result


def horizon_ensemble_predict(
    predictions: Dict[str, np.ndarray],
    weights_by_horizon: Dict[int, Dict[str, float]]
) -> np.ndarray:
    """Combine predictions with horizon-specific weights.

    Applies different weights at each forecast horizon. For a 12-step
    forecast, uses weights[1] at step 1, weights[2] at step 2, etc.

    Args:
        predictions: Dictionary mapping model names to prediction arrays
                    of shape (horizon_length,).
        weights_by_horizon: {horizon_index: {model_name: weight}}.
                           Horizons indexed from 1.

    Returns:
        Ensemble prediction array of shape (horizon_length,).

    Raises:
        ValueError: If inputs are invalid or mismatched.

    Example:
        >>> preds = {'m1': np.array([1.0, 2.0]), 'm2': np.array([1.1, 1.9])}
        >>> w_by_h = {1: {'m1': 0.4, 'm2': 0.6},
        ...           2: {'m1': 0.6, 'm2': 0.4}}
        >>> ens = horizon_ensemble_predict(preds, w_by_h)
        >>> print(ens)  # [1.06, 1.94]
    """
    if not predictions:
        raise ValueError("predictions cannot be empty")

    if not weights_by_horizon:
        raise ValueError("weights_by_horizon cannot be empty")

    pred_arrays = list(predictions.values())
    horizon = len(pred_arrays[0])

    result = np.zeros(horizon, dtype=float)

    for h in range(horizon):
        horizon_idx = h + 1
        h_weights = weights_by_horizon.get(
            horizon_idx,
            weights_by_horizon.get(1, {})
        )

        if not h_weights:
            warnings.warn(
                f"No weights found for horizon {horizon_idx}, "
                f"falling back to horizon 1"
            )
            continue

        for model, pred in predictions.items():
            w = h_weights.get(model, 0.0)
            result[h] += w * float(pred[h])

    return result


class StackingMetaLearner:
    """Ridge regression meta-learner for model stacking.

    Combines base model predictions using a Ridge regression meta-model.
    This allows learning optimal nonlinear combinations of base predictions.

    Attributes:
        alpha: Regularization strength for Ridge regression.
        coef_: Learned model coefficients (normalized to sum to 1).
        intercept_: Meta-learner intercept (typically 0).
        _is_fitted: Whether the meta-learner has been fitted.

    Example:
        >>> meta = StackingMetaLearner(alpha=10.0)
        >>> X = np.array([[0.5, 0.8], [0.6, 0.7], [0.4, 0.9]])  # 3 samples, 2 models
        >>> y = np.array([0.6, 0.65, 0.7])  # Actual targets
        >>> meta.fit(X, y)
        >>> preds = np.array([[0.55, 0.8]])
        >>> ensemble = meta.predict(preds)
    """

    def __init__(self, alpha: float = 10.0):
        """Initialize meta-learner.

        Args:
            alpha: L2 regularization strength. Higher values increase
                  regularization (prevent overfitting). Default 10.0.

        Raises:
            ValueError: If alpha <= 0.
        """
        if alpha <= 0:
            raise ValueError(f"alpha must be positive, got {alpha}")

        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = 0.0
        self._is_fitted = False

    def fit(
        self,
        predictions_matrix: np.ndarray,
        actuals: np.ndarray
    ):
        """Fit meta-learner on base model predictions.

        Args:
            predictions_matrix: Array of shape (n_samples, n_models).
                               Each row is predictions from all base models
                               for one sample.
            actuals: Target values of shape (n_samples,).

        Raises:
            ValueError: If shapes are mismatched or inputs are invalid.
            ImportError: If sklearn is not installed.

        Side effects:
            Sets self.coef_, self.intercept_, and self._is_fitted.
        """
        try:
            from sklearn.linear_model import Ridge
        except ImportError:
            raise ImportError(
                "scikit-learn is required for StackingMetaLearner. "
                "Install it with: pip install scikit-learn"
            )

        predictions_matrix = np.asarray(predictions_matrix, dtype=float)
        actuals = np.asarray(actuals, dtype=float)

        if predictions_matrix.ndim != 2:
            raise ValueError(
                f"predictions_matrix must be 2D, got shape {predictions_matrix.shape}"
            )

        if len(predictions_matrix) != len(actuals):
            raise ValueError(
                f"predictions_matrix and actuals have mismatched lengths: "
                f"{len(predictions_matrix)} vs {len(actuals)}"
            )

        if len(actuals) < 2:
            raise ValueError(
                f"Need at least 2 samples for fitting, got {len(actuals)}"
            )

        # Fit Ridge regression
        model = Ridge(
            alpha=self.alpha,
            fit_intercept=True,
            positive=True
        )
        model.fit(predictions_matrix, actuals)

        # Normalize coefficients to sum to 1
        coef_sum = np.sum(model.coef_)
        if coef_sum > 0:
            self.coef_ = model.coef_ / coef_sum
        else:
            # Fallback: uniform weights
            warnings.warn(
                "Ridge regression produced non-positive weights. "
                "Falling back to uniform weights."
            )
            self.coef_ = np.ones_like(model.coef_) / len(model.coef_)

        self.intercept_ = 0.0
        self._is_fitted = True

    def predict(self, predictions_matrix: np.ndarray) -> np.ndarray:
        """Predict using meta-learner.

        Args:
            predictions_matrix: Array of shape (n_samples, n_models)
                               or (n_models,) for single prediction.

        Returns:
            Ensemble predictions of appropriate shape.

        Raises:
            RuntimeError: If meta-learner has not been fitted.
            ValueError: If input shape is invalid.
        """
        if not self._is_fitted:
            raise RuntimeError(
                "StackingMetaLearner has not been fitted. "
                "Call fit() first."
            )

        predictions_matrix = np.asarray(predictions_matrix, dtype=float)

        # Handle 1D input (single prediction)
        if predictions_matrix.ndim == 1:
            if len(predictions_matrix) != len(self.coef_):
                raise ValueError(
                    f"Input has {len(predictions_matrix)} models, "
                    f"but meta-learner expects {len(self.coef_)}"
                )
            return np.dot(predictions_matrix, self.coef_) + self.intercept_

        # Handle 2D input (multiple predictions)
        if predictions_matrix.ndim != 2:
            raise ValueError(
                f"predictions_matrix must be 1D or 2D, "
                f"got shape {predictions_matrix.shape}"
            )

        if predictions_matrix.shape[1] != len(self.coef_):
            raise ValueError(
                f"Input has {predictions_matrix.shape[1]} models, "
                f"but meta-learner expects {len(self.coef_)}"
            )

        return predictions_matrix @ self.coef_ + self.intercept_

    @property
    def weights(self) -> np.ndarray:
        """Get normalized model weights.

        Returns:
            Array of learned weights, or empty array if not fitted.
        """
        return self.coef_ if self.coef_ is not None else np.array([])

    def __repr__(self) -> str:
        status = "fitted" if self._is_fitted else "unfitted"
        return f"StackingMetaLearner(alpha={self.alpha}, status={status})"
