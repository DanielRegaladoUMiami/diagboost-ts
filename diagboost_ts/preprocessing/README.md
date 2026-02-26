# `preprocessing/` — Profiling, Transformations & Differencing

This module handles everything that happens before model training: understanding the series characteristics, selecting the optimal transformation, and applying fractional differencing for stationarity.

## Files

### `profiling.py` — Series Profiling

Generates a comprehensive statistical profile of the input series using STL decomposition, stationarity tests, and outlier detection.

```python
from diagboost_ts.preprocessing.profiling import profile_series
import pandas as pd

profile = profile_series(pd.Series(y), freq='M', seasonal_period=12)
```

**`SeriesProfile` attributes:**
- `n`, `mean`, `std`, `skewness`, `kurtosis` — Basic statistics
- `trend_strength` — Ratio of trend variance to total (0–1), from STL
- `seasonal_strength` — Ratio of seasonal variance to total (0–1), from STL
- `adf_statistic`, `adf_pvalue` — Augmented Dickey-Fuller test
- `kpss_statistic`, `kpss_pvalue` — KPSS test
- `stationarity_interpretation` — Human-readable stationarity assessment
- `n_outliers_iqr` — Count of IQR-based outliers
- `decomposition` — Dict with `trend`, `seasonal`, `residual` arrays

**STL decomposition** uses `statsmodels.tsa.seasonal.STL` with `period=seasonal_period` and an odd smoother window of at least 7.

### `transformations.py` — Transformation Grid

Evaluates multiple variance-stabilizing transformations and selects the best one via cross-validation.

```python
from diagboost_ts.preprocessing.transformations import TransformationGrid

grid = TransformationGrid(['none', 'log', 'sqrt', 'boxcox', 'yeojohnson'])
grid.apply(y)
best = grid.select_best(y, cv_folds=5)
```

**Supported transformations:**
- **Identity** — No transformation
- **Log** — `ln(y + ε)` with small epsilon for numerical stability
- **Square root** — `√y`
- **Box-Cox** — `(y^λ - 1) / λ`, with λ optimized via maximum likelihood
- **Yeo-Johnson** — Extension of Box-Cox that handles negative values

Selection uses time series CV with a naive forecaster, measuring RMSE in the original scale to ensure the transformation actually helps forecasting.

### `differencing.py` — Fractional Differencing

Implements fractional differencing (Hosking 1981) to achieve stationarity while preserving as much memory as possible.

```python
from diagboost_ts.preprocessing.differencing import find_minimum_fractional_d

d = find_minimum_fractional_d(y, seasonal_period=12)
# d ∈ [0, 1] — minimum order where ADF rejects non-stationarity
```

**Why fractional?** Integer differencing (`d=1`) often over-differences the series, destroying long-range dependence that could improve forecasts. Fractional differencing finds the minimum `d` that achieves stationarity, preserving maximum predictive information.

The algorithm searches `d` from 0 to 1 in steps of 0.05, applying fractional differencing weights `w_k = -w_{k-1} × (d-k+1)/k` and testing with ADF (regression='ct') at each step.
