"""Cross-validation evaluation metrics and result aggregation.

Provides data classes and functions for computing and aggregating
performance metrics across CV folds.
"""

import numpy as np
import pandas as pd
from typing import List, Optional
from dataclasses import dataclass, field


@dataclass
class FoldResult:
    """Results from a single cross-validation fold evaluation.

    Attributes
    ----------
    fold_number : int
        Zero-indexed fold number.
    window_type : str
        Either 'expanding' or 'sliding'.
    model_name : str
        Name of the model (e.g., 'SARIMAX', 'Prophet').
    transform_name : str
        Name of the transform applied (e.g., 'log', 'diff', 'none').
    fourier_k : int
        Number of Fourier terms used.
    rmse : float
        Root mean squared error for this fold.
    mae : float
        Mean absolute error for this fold.
    mase : float
        Mean absolute scaled error (scaled by naive forecast).
    predictions : np.ndarray
        Point predictions on validation set.
    actuals : np.ndarray
        Actual values on validation set.
    residuals : np.ndarray
        Residuals (actuals - predictions) on validation set.
    """
    fold_number: int
    window_type: str
    model_name: str
    transform_name: str
    fourier_k: int
    rmse: float
    mae: float
    mase: float
    predictions: np.ndarray
    actuals: np.ndarray
    residuals: np.ndarray


@dataclass
class CVResult:
    """Aggregated cross-validation results across all folds.

    Attributes
    ----------
    model_name : str
        Name of the model.
    transform_name : str
        Name of the transform applied.
    fourier_k : int
        Number of Fourier terms used.
    window_type : str
        Either 'expanding' or 'sliding'.
    mean_rmse : float
        Mean RMSE across all folds.
    std_rmse : float
        Standard deviation of RMSE across folds.
    mean_mae : float
        Mean MAE across all folds.
    mean_mase : float
        Mean MASE across all folds.
    fold_results : List[FoldResult]
        Individual fold results.
    all_residuals : np.ndarray
        Concatenated out-of-fold residuals from all validation sets.
    all_predictions : np.ndarray
        Concatenated out-of-fold predictions from all validation sets.
    all_actuals : np.ndarray
        Concatenated actual values from all validation sets.
    """
    model_name: str
    transform_name: str
    fourier_k: int
    window_type: str
    mean_rmse: float
    std_rmse: float
    mean_mae: float
    mean_mase: float
    fold_results: List[FoldResult]
    all_residuals: np.ndarray
    all_predictions: np.ndarray
    all_actuals: np.ndarray


def compute_rmse(actuals: np.ndarray, predictions: np.ndarray) -> float:
    """Compute root mean squared error.

    Parameters
    ----------
    actuals : np.ndarray
        Actual values.
    predictions : np.ndarray
        Predicted values.

    Returns
    -------
    float
        RMSE value.
    """
    se = np.square(actuals - predictions)
    return float(np.sqrt(np.mean(se)))


def compute_mae(actuals: np.ndarray, predictions: np.ndarray) -> float:
    """Compute mean absolute error.

    Parameters
    ----------
    actuals : np.ndarray
        Actual values.
    predictions : np.ndarray
        Predicted values.

    Returns
    -------
    float
        MAE value.
    """
    return float(np.mean(np.abs(actuals - predictions)))


def compute_mase(
    actuals: np.ndarray,
    predictions: np.ndarray,
    y_train: Optional[np.ndarray] = None
) -> float:
    """Compute mean absolute scaled error.

    MASE is scaled by the MAE of a naive (lag-1) forecast on the
    training set. This allows comparison across series with different scales.

    Parameters
    ----------
    actuals : np.ndarray
        Actual values in validation set.
    predictions : np.ndarray
        Predicted values.
    y_train : np.ndarray, optional
        Training set values. If None, uses a scale of 1.0.

    Returns
    -------
    float
        MASE value.
    """
    mae_pred = np.mean(np.abs(actuals - predictions))

    if y_train is None or len(y_train) < 2:
        # Default to scale=1 if no training data available
        return float(mae_pred)

    # Naive (lag-1) forecast scale
    naive_errors = np.diff(y_train)
    scale = np.mean(np.abs(naive_errors))

    if scale < 1e-10:
        # Avoid division by zero; return MAE
        return float(mae_pred)

    return float(mae_pred / scale)


def aggregate_fold_results(fold_results: List[FoldResult]) -> CVResult:
    """Aggregate individual fold results into a single CVResult.

    Parameters
    ----------
    fold_results : List[FoldResult]
        List of FoldResult objects from all folds.

    Returns
    -------
    CVResult
        Aggregated cross-validation result.

    Raises
    ------
    ValueError
        If fold_results is empty.
    """
    if not fold_results:
        raise ValueError("fold_results cannot be empty")

    rmses = np.array([f.rmse for f in fold_results])
    maes = np.array([f.mae for f in fold_results])
    mases = np.array([f.mase for f in fold_results])

    all_resid = np.concatenate([f.residuals for f in fold_results])
    all_pred = np.concatenate([f.predictions for f in fold_results])
    all_actual = np.concatenate([f.actuals for f in fold_results])

    return CVResult(
        model_name=fold_results[0].model_name,
        transform_name=fold_results[0].transform_name,
        fourier_k=fold_results[0].fourier_k,
        window_type=fold_results[0].window_type,
        mean_rmse=float(np.mean(rmses)),
        std_rmse=float(np.std(rmses)),
        mean_mae=float(np.mean(maes)),
        mean_mase=float(np.mean(mases)),
        fold_results=fold_results,
        all_residuals=all_resid,
        all_predictions=all_pred,
        all_actuals=all_actual
    )


def create_cv_summary_table(cv_results: List[CVResult]) -> pd.DataFrame:
    """Create a summary table of all cross-validation configurations.

    Sorts by RMSE (ascending) and adds a rank column.

    Parameters
    ----------
    cv_results : List[CVResult]
        List of aggregated CV results.

    Returns
    -------
    pd.DataFrame
        Summary table with columns: Model, Transform, Fourier_K, Window,
        RMSE_mean, RMSE_std, MAE_mean, MASE_mean, Rank.

    Examples
    --------
    >>> summary = create_cv_summary_table(cv_results)
    >>> summary.loc[0, 'Rank']  # Best performing config
    1
    """
    rows = []

    for result in cv_results:
        rows.append({
            'Model': result.model_name,
            'Transform': result.transform_name,
            'Fourier_K': result.fourier_k,
            'Window': result.window_type,
            'RMSE_mean': round(result.mean_rmse, 4),
            'RMSE_std': round(result.std_rmse, 4),
            'MAE_mean': round(result.mean_mae, 4),
            'MASE_mean': round(result.mean_mase, 4),
        })

    df = pd.DataFrame(rows).sort_values('RMSE_mean').reset_index(drop=True)
    df['Rank'] = range(1, len(df) + 1)

    return df


def residual_diagnostics(residuals: np.ndarray) -> dict:
    """Compute diagnostic statistics for residuals.

    Parameters
    ----------
    residuals : np.ndarray
        Array of residuals (out-of-fold or in-sample).

    Returns
    -------
    dict
        Dictionary containing: mean, std, min, max, skewness, kurtosis.
    """
    from scipy import stats

    return {
        'mean': float(np.mean(residuals)),
        'std': float(np.std(residuals)),
        'min': float(np.min(residuals)),
        'max': float(np.max(residuals)),
        'skewness': float(stats.skew(residuals)),
        'kurtosis': float(stats.kurtosis(residuals)),
    }
