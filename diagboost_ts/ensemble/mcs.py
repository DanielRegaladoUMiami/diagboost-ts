"""Model Confidence Set (MCS) implementation based on Hansen (2011).

This module implements the Model Confidence Set procedure for identifying
a set of statistically indistinguishable superior models from a universe
of candidate models based on loss differential distributions.

Reference:
    Hansen, P. R., Lunde, A., & Nason, J. M. (2011).
    "The model confidence set." Econometric Reviews, 30(2), 160-201.
"""

import numpy as np
from typing import Dict, Set, Tuple
import warnings


class ModelConfidenceSet:
    """Hansen (2011) Model Confidence Set.

    Identifies a set of models that are statistically indistinguishable
    from the best model at a given confidence level through bootstrap
    hypothesis testing on loss differentials.

    Attributes:
        loss_dict_: Dictionary of loss arrays for each model.
        mcs_: Set of model names in the confidence set.
        model_losses_: Mean loss for each model.
        alpha_: Significance level.
        n_bootstrap_: Number of bootstrap samples.
        _is_fitted: Whether the MCS has been computed.

    Example:
        >>> losses = {
        ...     'model_a': np.array([0.5, 0.6, 0.7, 0.65]),
        ...     'model_b': np.array([0.51, 0.62, 0.72, 0.66]),
        ...     'model_c': np.array([0.8, 0.9, 1.0, 0.95])
        ... }
        >>> mcs = ModelConfidenceSet(alpha=0.10)
        >>> mcs.fit(losses)
        >>> print(mcs.get_mcs())  # Returns {'model_a', 'model_b'}
    """

    def __init__(
        self,
        alpha: float = 0.10,
        n_bootstrap: int = 1000,
        seed: int = None
    ):
        """Initialize Model Confidence Set.

        Args:
            alpha: Significance level for hypothesis tests. Default 0.10
                  corresponds to 90% confidence set.
            n_bootstrap: Number of bootstrap samples. Default 1000.
            seed: Random seed for reproducibility. Default None.

        Raises:
            ValueError: If alpha not in (0, 1) or n_bootstrap <= 0.
        """
        if not (0 < alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if n_bootstrap <= 0:
            raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}")

        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        self.seed = seed

        self.loss_dict_ = None
        self.mcs_ = set()
        self.model_losses_ = {}
        self.elimination_history_ = []
        self._is_fitted = False

        if seed is not None:
            np.random.seed(seed)

    def fit(self, loss_dict: Dict[str, np.ndarray]):
        """Compute Model Confidence Set.

        Iteratively eliminates the worst model until the hypothesis that
        all remaining models have equal expected loss cannot be rejected.

        Args:
            loss_dict: Dictionary {model_name: loss_array}.
                      Arrays should have same length (one loss per period).
                      Losses should be positive (e.g., squared errors).

        Raises:
            ValueError: If loss_dict is empty or arrays have mismatched lengths.

        Side effects:
            Sets self.mcs_, self.model_losses_, and self._is_fitted.
        """
        if not loss_dict:
            raise ValueError("loss_dict cannot be empty")

        # Validate and convert to numpy arrays
        validated_losses = {}
        n_periods = None

        for model, losses in loss_dict.items():
            losses_arr = np.asarray(losses, dtype=float)

            if losses_arr.ndim != 1:
                raise ValueError(
                    f"Losses for {model} must be 1D array, "
                    f"got shape {losses_arr.shape}"
                )

            if n_periods is None:
                n_periods = len(losses_arr)
            elif len(losses_arr) != n_periods:
                raise ValueError(
                    f"Length mismatch: {model} has {len(losses_arr)} "
                    f"periods, expected {n_periods}"
                )

            validated_losses[model] = losses_arr

        if n_periods < 2:
            raise ValueError(f"Need at least 2 periods, got {n_periods}")

        self.loss_dict_ = validated_losses

        # Compute mean losses for reference
        self.model_losses_ = {
            model: np.mean(losses)
            for model, losses in validated_losses.items()
        }

        # Initialize MCS with all models
        remaining_models = set(validated_losses.keys())
        self.elimination_history_ = []

        # Iteratively eliminate worst model
        while len(remaining_models) > 1:
            # Test if remaining models are statistically equivalent
            t_stat = self._compute_test_statistic(remaining_models)
            p_value = self._compute_p_value(remaining_models, t_stat)

            if p_value > self.alpha:
                # Cannot reject H0: models are equivalent
                break

            # Reject H0: eliminate worst model
            worst_model = self._find_worst_model(remaining_models)
            self.elimination_history_.append({
                'eliminated': worst_model,
                't_stat': t_stat,
                'p_value': p_value,
                'remaining_count': len(remaining_models) - 1
            })
            remaining_models.remove(worst_model)

        self.mcs_ = remaining_models
        self._is_fitted = True

    def get_mcs(self) -> Set[str]:
        """Return the Model Confidence Set.

        Returns:
            Set of model names that are statistically indistinguishable
            from the best model.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if not self._is_fitted:
            raise RuntimeError(
                "ModelConfidenceSet has not been fitted. Call fit() first."
            )
        return self.mcs_.copy()

    def _compute_test_statistic(self, models: Set[str]) -> float:
        """Compute test statistic T_R for given model set.

        T_R = max_{i,j in R} sqrt(n) * |mean(d_ij)|  / std(d_ij)

        where d_ij = loss_i - loss_j are loss differentials.
        """
        max_t_stat = 0.0
        n_periods = len(self.loss_dict_[next(iter(models))])

        models_list = list(models)
        for i in range(len(models_list)):
            for j in range(i + 1, len(models_list)):
                m_i, m_j = models_list[i], models_list[j]
                loss_diff = (
                    self.loss_dict_[m_i] - self.loss_dict_[m_j]
                )

                mean_diff = np.mean(loss_diff)
                std_diff = np.std(loss_diff, ddof=1)

                if std_diff > 1e-10:
                    t_stat = np.sqrt(n_periods) * np.abs(mean_diff) / std_diff
                    max_t_stat = max(max_t_stat, t_stat)

        return max_t_stat

    def _compute_p_value(
        self,
        models: Set[str],
        observed_t_stat: float
    ) -> float:
        """Compute p-value via stationary bootstrap on loss differentials.

        Uses stationary bootstrap to estimate null distribution of T_R
        under hypothesis that all models have equal expected loss.
        """
        n_periods = len(self.loss_dict_[next(iter(models))])
        models_list = list(models)

        # Center loss differentials
        centered_diffs = {}
        for i in range(len(models_list)):
            for j in range(i + 1, len(models_list)):
                m_i, m_j = models_list[i], models_list[j]
                diff = self.loss_dict_[m_i] - self.loss_dict_[m_j]
                diff_centered = diff - np.mean(diff)
                centered_diffs[(m_i, m_j)] = diff_centered

        # Bootstrap statistic distribution
        bootstrap_stats = []
        for b in range(self.n_bootstrap):
            # Stationary bootstrap with average block length 1/(1-0.8)=5
            lambda_param = 0.8  # Exponential block length parameter
            block_indices = self._stationary_bootstrap_indices(
                n_periods, lambda_param
            )

            max_boot_t = 0.0
            for (m_i, m_j), diff in centered_diffs.items():
                boot_diff = diff[block_indices]
                mean_boot = np.mean(boot_diff)
                std_boot = np.std(boot_diff, ddof=1)

                if std_boot > 1e-10:
                    boot_t = np.sqrt(n_periods) * np.abs(mean_boot) / std_boot
                    max_boot_t = max(max_boot_t, boot_t)

            bootstrap_stats.append(max_boot_t)

        bootstrap_stats = np.array(bootstrap_stats)
        p_value = np.mean(bootstrap_stats >= observed_t_stat)

        return p_value

    @staticmethod
    def _stationary_bootstrap_indices(n: int, lambda_param: float) -> np.ndarray:
        """Generate stationary bootstrap indices.

        Generates block bootstrap indices where block length follows
        exponential distribution with parameter lambda.

        Args:
            n: Length of time series.
            lambda_param: Exponential distribution parameter in (0, 1).
                         Higher values → longer blocks.

        Returns:
            Array of indices with replacement.
        """
        indices = []
        t = 0
        while t < n:
            # Draw block length from exponential
            block_length = np.random.geometric(1 - lambda_param)
            start = np.random.randint(0, n)

            for _ in range(block_length):
                if t >= n:
                    break
                indices.append((start + len(indices)) % n)
                t += 1

        return np.array(indices[:n], dtype=int)

    def _find_worst_model(self, models: Set[str]) -> str:
        """Find model with highest mean loss."""
        return max(models, key=lambda m: self.model_losses_[m])

    def summary(self) -> str:
        """Return summary of Model Confidence Set results.

        Returns:
            Formatted string with MCS composition and test history.
        """
        if not self._is_fitted:
            return "ModelConfidenceSet not fitted"

        lines = [
            f"Model Confidence Set (α={self.alpha})",
            f"{'='*50}",
            f"Models in MCS: {sorted(self.mcs_)}",
            f"Size: {len(self.mcs_)}",
            f"",
            "Elimination History:",
        ]

        for step, record in enumerate(self.elimination_history_, 1):
            lines.append(
                f"  Step {step}: Eliminated '{record['eliminated']}' "
                f"(p={record['p_value']:.4f}, "
                f"remaining={record['remaining_count']})"
            )

        lines.append(f"")
        lines.append("Mean Losses:")
        for model in sorted(self.model_losses_.keys()):
            mcs_marker = "*" if model in self.mcs_ else " "
            lines.append(
                f"  {mcs_marker} {model}: {self.model_losses_[model]:.6f}"
            )

        return "\n".join(lines)

    def __repr__(self) -> str:
        status = "fitted" if self._is_fitted else "unfitted"
        return (
            f"ModelConfidenceSet(alpha={self.alpha}, "
            f"n_bootstrap={self.n_bootstrap}, status={status})"
        )
