"""Time series cross-validation window generators.

Provides functions to generate expanding and sliding window CV folds
for time series data, respecting temporal ordering constraints.
"""

import numpy as np
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class CVFold:
    """A single CV fold with train/validation indices.

    Attributes
    ----------
    fold_number : int
        Zero-indexed fold number.
    train_indices : np.ndarray
        Indices for training set (1D array).
    val_indices : np.ndarray
        Indices for validation set (1D array).
    window_type : str
        Either 'expanding' or 'sliding' to indicate CV strategy.
    """
    fold_number: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    window_type: str


def generate_expanding_windows(
    n: int,
    min_train_size: int,
    val_size: int,
    max_folds: int = 10
) -> List[CVFold]:
    """Generate expanding window cross-validation folds.

    In expanding windows, the training set grows by val_size at each fold,
    while the validation set slides forward by val_size. This respects
    the temporal ordering of time series data.

    Parameters
    ----------
    n : int
        Total length of the time series.
    min_train_size : int
        Minimum size of the initial training set.
    val_size : int
        Size of the validation window (forecast horizon).
    max_folds : int, optional
        Maximum number of folds to generate (default: 10).

    Returns
    -------
    List[CVFold]
        List of CVFold objects in chronological order.

    Examples
    --------
    >>> folds = generate_expanding_windows(n=100, min_train_size=50, val_size=10)
    >>> len(folds)
    4
    >>> folds[0].train_indices
    array([ 0,  1, ..., 49])
    >>> folds[0].val_indices
    array([50, 51, ..., 59])
    """
    folds = []
    fold_num = 0
    start_val = min_train_size

    while start_val + val_size <= n and fold_num < max_folds:
        train_idx = np.arange(0, start_val, dtype=np.int64)
        val_idx = np.arange(start_val, start_val + val_size, dtype=np.int64)

        folds.append(
            CVFold(
                fold_number=fold_num,
                train_indices=train_idx,
                val_indices=val_idx,
                window_type='expanding'
            )
        )

        start_val += val_size
        fold_num += 1

    return folds


def generate_sliding_windows(
    n: int,
    train_size: int,
    val_size: int,
    step_size: Optional[int] = None,
    max_folds: int = 10
) -> List[CVFold]:
    """Generate sliding window cross-validation folds.

    In sliding windows, both training and validation windows have fixed size
    and slide forward together. This is computationally cheaper than expanding
    windows when training on large datasets.

    Parameters
    ----------
    n : int
        Total length of the time series.
    train_size : int
        Size of the training window (fixed across folds).
    val_size : int
        Size of the validation window (forecast horizon).
    step_size : int, optional
        Number of steps to move window forward each fold. If None,
        defaults to val_size (no overlap between validation sets).
    max_folds : int, optional
        Maximum number of folds to generate (default: 10).

    Returns
    -------
    List[CVFold]
        List of CVFold objects in chronological order.

    Examples
    --------
    >>> folds = generate_sliding_windows(n=100, train_size=50, val_size=10, step_size=10)
    >>> len(folds)
    4
    >>> folds[0].train_indices
    array([ 0,  1, ..., 49])
    >>> folds[1].train_indices
    array([10, 11, ..., 59])
    """
    if step_size is None:
        step_size = val_size

    folds = []
    fold_num = 0
    start_train = 0

    while start_train + train_size + val_size <= n and fold_num < max_folds:
        train_idx = np.arange(
            start_train,
            start_train + train_size,
            dtype=np.int64
        )
        val_start = start_train + train_size
        val_idx = np.arange(
            val_start,
            val_start + val_size,
            dtype=np.int64
        )

        folds.append(
            CVFold(
                fold_number=fold_num,
                train_indices=train_idx,
                val_indices=val_idx,
                window_type='sliding'
            )
        )

        start_train += step_size
        fold_num += 1

    return folds


def generate_cv_folds(
    n: int,
    strategy: str,
    horizon: int,
    min_train_size: Optional[int] = None,
    n_folds: int = 5
) -> dict:
    """Generate cross-validation folds based on specified strategy.

    This is the main entry point for generating CV folds. It supports
    expanding windows, sliding windows, or both.

    Parameters
    ----------
    n : int
        Total length of the time series.
    strategy : str
        CV strategy: 'expanding', 'sliding', or 'both'.
    horizon : int
        Forecast horizon (validation set size).
    min_train_size : int, optional
        Minimum training set size for expanding windows. If None,
        defaults to max(24, n // 3).
    n_folds : int, optional
        Maximum number of folds per strategy (default: 5).

    Returns
    -------
    dict
        Dictionary with 'expanding' and/or 'sliding' keys, each mapping
        to a list of CVFold objects.

    Raises
    ------
    ValueError
        If strategy is not one of 'expanding', 'sliding', or 'both'.

    Examples
    --------
    >>> folds_dict = generate_cv_folds(n=200, strategy='both', horizon=12)
    >>> 'expanding' in folds_dict
    True
    >>> 'sliding' in folds_dict
    True
    >>> len(folds_dict['expanding'])
    5
    """
    if strategy not in ('expanding', 'sliding', 'both'):
        raise ValueError(
            f"strategy must be 'expanding', 'sliding', or 'both', got '{strategy}'"
        )

    if min_train_size is None:
        min_train_size = max(24, n // 3)

    result = {}

    if strategy in ('expanding', 'both'):
        result['expanding'] = generate_expanding_windows(
            n=n,
            min_train_size=min_train_size,
            val_size=horizon,
            max_folds=n_folds
        )

    if strategy in ('sliding', 'both'):
        train_size = max(24, n // 2)
        result['sliding'] = generate_sliding_windows(
            n=n,
            train_size=train_size,
            val_size=horizon,
            step_size=horizon,  # no overlap
            max_folds=n_folds
        )

    return result
