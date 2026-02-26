# `cv/` — Cross-Validation

This module handles temporal cross-validation: generating train/validation folds that respect time ordering, computing metrics, and aggregating results.

## Files

### `windows.py` — Fold Generation

Generates cross-validation folds using expanding or sliding windows.

```python
from diagboost_ts.cv.windows import generate_cv_folds

folds = generate_cv_folds(
    n=144,
    n_folds=5,
    min_train_size=48,
    horizon=12,
    strategy='both'     # 'expanding', 'sliding', or 'both'
)
# Returns dict: {'expanding': [CVFold, ...], 'sliding': [CVFold, ...]}
```

**Expanding window:** Training set grows with each fold — fold 1 uses the least data, fold K uses the most. Mimics how models are updated in practice as new data arrives.

**Sliding window:** Fixed-size training window slides forward. Tests model performance under a consistent data regime.

**"Both" strategy:** Runs both expanding and sliding, giving more robust estimates. This is the default in DiagBoostTS.

All folds respect temporal ordering — validation data always comes after training data, preventing future information leakage.

### `evaluation.py` — Metrics & Aggregation

Computes per-fold metrics and aggregates across folds.

```python
from diagboost_ts.cv.evaluation import compute_mase, aggregate_fold_results

mase = compute_mase(y_true, y_pred, seasonal_period=12, y_train=y_train)
```

**Metrics:**
- **RMSE** — Root Mean Squared Error (penalizes large errors)
- **MAE** — Mean Absolute Error (robust to outliers)
- **MASE** — Mean Absolute Scaled Error (scale-free, relative to naive seasonal)
- **MAPE** — Mean Absolute Percentage Error (percentage-based)
- **SMAPE** — Symmetric MAPE (bounded between 0% and 200%)

**MASE** is the primary metric because it's scale-independent and benchmarks against the strongest simple baseline (seasonal naive).

`CVResult` aggregates all fold results into mean and standard deviation for each metric, enabling both performance assessment and uncertainty around that assessment.
