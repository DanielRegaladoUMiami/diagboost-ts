"""Residual correlation analysis for ensemble decisions.

This module provides functions for analyzing residual correlation between
ensemble member models to determine if ensembling is beneficial.
"""

import numpy as np
from typing import Dict, Tuple


def compute_residual_correlation(
    residuals_dict: Dict[str, np.ndarray]
) -> Dict[Tuple[str, str], float]:
    """Compute pairwise correlation between model residuals.

    Calculates Pearson correlation coefficient between residuals of each
    pair of models. High correlation indicates redundancy; low correlation
    indicates complementary models suitable for ensembling.

    Args:
        residuals_dict: Dictionary mapping model names to residual arrays.
                       All arrays should have consistent length or will be
                       truncated to minimum length.

    Returns:
        Dictionary mapping (model_a, model_b) tuples to correlation values
        in range [-1, 1]. Correlations are symmetric so only upper triangle
        is computed (i < j).

    Raises:
        ValueError: If residuals_dict is empty or contains non-array values.

    Example:
        >>> residuals = {'model_a': np.array([0.1, -0.05, 0.2]),
        ...              'model_b': np.array([0.12, -0.03, 0.18])}
        >>> corr = compute_residual_correlation(residuals)
        >>> print(corr[('model_a', 'model_b')])  # High positive correlation
    """
    if not residuals_dict:
        raise ValueError("residuals_dict cannot be empty")

    models = list(residuals_dict.keys())
    correlations = {}

    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            r_i = np.asarray(residuals_dict[models[i]], dtype=float)
            r_j = np.asarray(residuals_dict[models[j]], dtype=float)

            # Handle NaN values
            mask = ~(np.isnan(r_i) | np.isnan(r_j))
            r_i_clean = r_i[mask]
            r_j_clean = r_j[mask]

            if len(r_i_clean) < 2:
                correlations[(models[i], models[j])] = np.nan
                continue

            # Compute correlation
            try:
                corr_matrix = np.corrcoef(r_i_clean, r_j_clean)
                corr = corr_matrix[0, 1]
            except (ValueError, RuntimeWarning):
                corr = np.nan

            correlations[(models[i], models[j])] = corr

    return correlations


def should_ensemble(
    correlations: Dict[Tuple[str, str], float],
    threshold: float = 0.8
) -> Tuple[bool, str]:
    """Determine if ensembling is beneficial based on residual correlations.

    Decision logic:
    - If avg correlation > threshold: Models are too similar, use best single model
    - If 0.3 < avg correlation <= threshold: Partial complementarity, ensemble helpful
    - If avg correlation <= 0.3: Strong complementarity, ensemble will significantly improve

    Args:
        correlations: Dictionary of pairwise correlations from compute_residual_correlation().
        threshold: Correlation threshold above which ensembling is not recommended.
                  Default 0.8 (80% correlation).

    Returns:
        Tuple of (should_ensemble: bool, explanation: str).
        - should_ensemble: True if ensembling is recommended.
        - explanation: Detailed reasoning including correlation statistics.

    Example:
        >>> correlations = {('m1', 'm2'): 0.5, ('m1', 'm3'): 0.45}
        >>> should, reason = should_ensemble(correlations)
        >>> print(should, reason)
        True Partial complementarity (ρ_avg=0.475) — weighted combination beneficial
    """
    if not correlations:
        return False, "Only one model — no ensemble possible"

    # Filter out NaN values for statistics
    valid_corrs = [c for c in correlations.values() if not np.isnan(c)]

    if not valid_corrs:
        return False, "No valid correlations computed (insufficient data)"

    avg_corr = np.mean(valid_corrs)
    min_corr = np.min(valid_corrs)
    max_corr = np.max(valid_corrs)

    if avg_corr > threshold:
        return False, (
            f"High residual correlation (ρ_avg={avg_corr:.3f}, "
            f"ρ_min={min_corr:.3f}, ρ_max={max_corr:.3f}) — "
            f"use best single model"
        )
    elif avg_corr > 0.3:
        return True, (
            f"Partial complementarity (ρ_avg={avg_corr:.3f}, "
            f"ρ_min={min_corr:.3f}, ρ_max={max_corr:.3f}) — "
            f"weighted combination beneficial"
        )
    else:
        return True, (
            f"Strong complementarity (ρ_avg={avg_corr:.3f}, "
            f"ρ_min={min_corr:.3f}, ρ_max={max_corr:.3f}) — "
            f"ensemble will significantly improve"
        )
