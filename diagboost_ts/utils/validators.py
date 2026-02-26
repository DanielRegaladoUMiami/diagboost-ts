"""Input validation for DiagBoostTS.

This module provides comprehensive validation functions for time series inputs,
ensuring data quality and compatibility before processing.
"""
import numpy as np
import pandas as pd
from typing import Optional, Union, Tuple


def validate_series(
    y: Union[np.ndarray, pd.Series, pd.DataFrame, list],
    freq: Optional[str] = None
) -> Tuple[pd.Series, str]:
    """Validate and standardize the target time series.

    Performs comprehensive validation including type checking, length validation,
    numeric type verification, and frequency detection.

    Args:
        y: The target time series as array-like or pandas Series/DataFrame.
        freq: Optional frequency specification (M, W, D, Q, etc.).
            If None, will be detected from index or default to 'M'.

    Returns:
        Tuple[pd.Series, str]: Cleaned series and detected/specified frequency.

    Raises:
        TypeError: If y is not array-like or pandas object, or contains non-numeric data.
        ValueError: If series is too short, entirely NaN, or has invalid structure.

    Examples:
        >>> import pandas as pd
        >>> y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0] * 3)  # 15 observations
        >>> clean_y, freq = validate_series(y, freq='M')
        >>> len(clean_y)
        15

        >>> # From numpy array
        >>> y_np = np.array([1.0, 2.0, 3.0] * 5)
        >>> clean_y, freq = validate_series(y_np)
        >>> isinstance(clean_y, pd.Series)
        True
    """
    # Convert to pd.Series if needed
    if isinstance(y, np.ndarray):
        y = pd.Series(y)
    elif isinstance(y, list):
        y = pd.Series(y)
    elif isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(
                f"DataFrame must have exactly 1 column, got {y.shape[1]}. "
                "Please pass a single column as Series or extract the target column."
            )
        y = y.iloc[:, 0]

    if not isinstance(y, pd.Series):
        raise TypeError(
            f"y must be array-like or pd.Series, got {type(y).__name__}. "
            "Acceptable types: numpy.ndarray, list, pandas.Series, pandas.DataFrame (1 column)"
        )

    # Check length
    if len(y) < 10:
        raise ValueError(
            f"Series too short: {len(y)} observations. "
            "Minimum 10 observations required for reliable forecasting."
        )

    # Check numeric dtype
    if not np.issubdtype(y.dtype, np.number):
        raise TypeError(
            f"Series must contain numeric data, got dtype {y.dtype}. "
            "Please convert non-numeric values or select a numeric column."
        )

    # Check for all NaN
    if y.isna().all():
        raise ValueError(
            "Series is entirely NaN. "
            "Please provide a series with at least some valid numeric values."
        )

    # Frequency detection and standardization
    detected_freq = freq
    if freq is None:
        # Try to detect from index
        if (hasattr(y.index, 'freq') and y.index.freq is not None):
            detected_freq = y.index.freqstr
        else:
            detected_freq = 'M'  # Default assumption to monthly

    # Reset to clean integer index if no datetime index
    if not isinstance(y.index, pd.DatetimeIndex):
        y = y.reset_index(drop=True)

    return y, detected_freq


def validate_exogenous(
    X_exog: Union[None, np.ndarray, pd.Series, pd.DataFrame],
    y_length: int
) -> Optional[pd.DataFrame]:
    """Validate exogenous variables for consistency with target series.

    Ensures exogenous variables are properly formatted, have matching dimensions,
    and contain only numeric data.

    Args:
        X_exog: Exogenous variables as array-like or pandas object.
            Can be None if no exogenous variables are used.
        y_length: Length of the target time series.

    Returns:
        pd.DataFrame or None: Validated exogenous variables as DataFrame,
            or None if X_exog was None.

    Raises:
        TypeError: If X_exog contains non-numeric data or unsupported type.
        ValueError: If X_exog length doesn't match target series length.

    Examples:
        >>> import pandas as pd
        >>> y_len = 100
        >>> X = pd.DataFrame({'temp': np.random.randn(100), 'rainfall': np.random.randn(100)})
        >>> X_validated = validate_exogenous(X, y_len)
        >>> X_validated.shape[0] == y_len
        True

        >>> # Convert numpy array automatically
        >>> X_np = np.random.randn(100, 3)
        >>> X_validated = validate_exogenous(X_np, 100)
        >>> list(X_validated.columns)
        ['exog_0', 'exog_1', 'exog_2']
    """
    if X_exog is None:
        return None

    # Convert to DataFrame if needed
    if isinstance(X_exog, np.ndarray):
        if X_exog.ndim == 1:
            X_exog = X_exog.reshape(-1, 1)
        X_exog = pd.DataFrame(
            X_exog,
            columns=[f'exog_{i}' for i in range(X_exog.shape[1])]
        )
    elif isinstance(X_exog, pd.Series):
        X_exog = X_exog.to_frame()

    if not isinstance(X_exog, pd.DataFrame):
        raise TypeError(
            f"X_exog must be array-like or DataFrame, got {type(X_exog).__name__}. "
            "Acceptable types: numpy.ndarray, pandas.Series, pandas.DataFrame"
        )

    # Check length matches target series
    if len(X_exog) != y_length:
        raise ValueError(
            f"X_exog length ({len(X_exog)}) must match y length ({y_length}). "
            "Both must have the same number of observations."
        )

    # Check all columns are numeric
    for col in X_exog.columns:
        if not np.issubdtype(X_exog[col].dtype, np.number):
            raise TypeError(
                f"Exogenous column '{col}' must be numeric, got dtype {X_exog[col].dtype}. "
                "All exogenous variables must contain only numeric data."
            )

    return X_exog


def validate_future_exogenous(
    X_future: Union[None, np.ndarray, pd.DataFrame],
    horizon: int,
    X_exog: Optional[pd.DataFrame] = None
) -> Optional[pd.DataFrame]:
    """Validate future exogenous values for forecasting horizon.

    Ensures future exogenous variables are provided when needed and have
    sufficient length for the forecast horizon.

    Args:
        X_future: Future exogenous values for the forecast horizon.
        horizon: Number of periods to forecast.
        X_exog: Training exogenous variables (for consistency checking).

    Returns:
        pd.DataFrame or None: Validated future exogenous variables,
            or None if no exogenous variables were used.

    Raises:
        ValueError: If exogenous variables provided in training but missing
            for forecasting, or if X_future is too short.

    Examples:
        >>> horizon = 12
        >>> X_exog = pd.DataFrame({'temp': np.random.randn(100)})
        >>> X_future = pd.DataFrame({'temp': np.random.randn(12)})
        >>> X_future_validated = validate_future_exogenous(X_future, horizon, X_exog)
        >>> len(X_future_validated) >= horizon
        True

        >>> # Missing future exogenous raises error
        >>> try:
        ...     validate_future_exogenous(None, 12, X_exog)
        ... except ValueError as e:
        ...     print("Caught expected error")
        Caught expected error
    """
    # Both None is okay
    if X_exog is None and X_future is None:
        return None

    # Must provide future exogenous if training exogenous were provided
    if X_exog is not None and X_future is None:
        raise ValueError(
            "X_exog was provided for training but X_future is missing for forecasting. "
            "You must provide future values for all exogenous variables "
            "at the same column positions."
        )

    # Only X_future provided without training exogenous is okay, but unusual
    if X_exog is None and X_future is not None:
        pass  # Continue to validate X_future length

    # Convert X_future to DataFrame if needed
    if isinstance(X_future, np.ndarray):
        if X_future.ndim == 1:
            X_future = X_future.reshape(-1, 1)
        col_names = (X_exog.columns.tolist() if X_exog is not None
                     else [f'exog_{i}' for i in range(X_future.shape[1])])
        X_future = pd.DataFrame(X_future, columns=col_names)

    if not isinstance(X_future, pd.DataFrame):
        raise TypeError(
            f"X_future must be array-like or DataFrame, got {type(X_future).__name__}"
        )

    # Check length for forecast horizon
    if len(X_future) < horizon:
        raise ValueError(
            f"X_future must have at least {horizon} rows (forecast horizon), "
            f"got {len(X_future)}. Please provide future exogenous values "
            f"for all {horizon} forecasting periods."
        )

    return X_future


def get_seasonal_period(freq: str) -> int:
    """Get seasonal period from frequency string.

    Maps common time series frequency strings to their seasonal periods,
    used for seasonal decomposition and SARIMAX modeling.

    Args:
        freq: Frequency specification string (M, W, D, Q, H, Y, etc.).
            Supports common pandas frequency aliases.

    Returns:
        int: Seasonal period corresponding to the frequency.
            Returns 12 as default if frequency is not recognized.

    Examples:
        >>> get_seasonal_period('M')
        12

        >>> get_seasonal_period('D')
        7

        >>> get_seasonal_period('Q')
        4

        >>> get_seasonal_period('H')
        24

        >>> get_seasonal_period('MS')  # Month start
        12

        >>> get_seasonal_period('W-MON')  # Weekly on Monday
        52

        >>> get_seasonal_period('unknown')  # Falls back to default
        12
    """
    # Comprehensive mapping of frequency strings to seasonal periods
    freq_map = {
        'M': 12, 'MS': 12, 'ME': 12, 'BM': 12, 'BMS': 12,
        'Q': 4, 'QS': 4, 'QE': 4, 'BQ': 4, 'BQS': 4,
        'W': 52, 'W-SUN': 52, 'W-MON': 52, 'W-TUE': 52,
        'W-WED': 52, 'W-THU': 52, 'W-FRI': 52, 'W-SAT': 52,
        'D': 7, 'B': 5,
        'H': 24, 'h': 24,
        'T': 60, 'min': 60,
        'S': 60,
        'Y': 1, 'YS': 1, 'YE': 1, 'A': 1, 'AS': 1, 'AE': 1, 'BA': 1, 'BAS': 1,
    }

    # Try exact match first for efficiency
    if freq in freq_map:
        return freq_map[freq]

    # Try prefix match for partially specified frequencies
    for key, val in freq_map.items():
        if freq.startswith(key):
            return val

    # Return default if no match found
    return 12
