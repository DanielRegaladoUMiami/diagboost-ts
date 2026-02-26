# DiagBoostTS API Reference

Complete API documentation for DiagBoostTS, a diagnostic-first time series forecasting library.

---

## DiagBoostTS

Main class for time series forecasting with integrated diagnostics.

```python
class DiagBoostTS(y, freq='M', config='quick', exog=None)
```

### Parameters

- **y** : np.ndarray
  - Input time series (1D array)
  - Required

- **freq** : str, default `'M'`
  - Frequency of the time series
  - Options: `'D'` (daily), `'W'` (weekly), `'M'` (monthly), `'Q'` (quarterly), `'Y'` (yearly)

- **config** : str or DiagBoostConfig, default `'quick'`
  - Configuration for the forecasting pipeline
  - String options: `'quick'` for default settings
  - Pass a `DiagBoostConfig` object for custom configuration

- **exog** : pd.DataFrame, optional
  - Exogenous variables (external features)
  - Index should align with forecast horizon
  - Default: `None`

### Methods

#### fit(horizon=None)

Run the complete forecasting and diagnostics pipeline.

```python
result = model.fit(horizon=12)
```

**Parameters:**
- **horizon** : int, optional
  - Number of periods to forecast
  - If `None`, uses `config.horizon`

**Returns:**
- `DiagBoostResult` — Complete forecast and diagnostics object

#### summary()

Print a configuration summary to console.

```python
model.summary()
```

---

## DiagBoostConfig

Configuration dataclass for DiagBoostTS forecasting pipeline.

```python
@dataclass
class DiagBoostConfig
```

### Parameters

#### Core Settings

- **horizon** : int, default `12`
  - Number of periods to forecast

- **freq** : str, default `'M'`
  - Time series frequency

- **confidence_levels** : list, default `[0.80, 0.95]`
  - Confidence levels for prediction intervals

- **verbose** : bool, default `True`
  - Enable informational logging

#### Algorithm Control

- **max_iterations** : int, default `10`
  - Maximum iterations for pipeline optimization

- **improvement_threshold** : float, default `0.001`
  - Minimum improvement to continue iterating (as fraction)

#### Preprocessing

- **transformations** : list, default `['log', 'box_cox', 'none']`
  - Candidate transformations to test
  - Options: `'log'`, `'box_cox'`, `'none'`

- **frac_diff_min** : float, default `0.0`
  - Minimum differencing order to test

- **frac_diff_max** : float, default `1.0`
  - Maximum differencing order to test

- **frac_diff_step** : float, default `0.1`
  - Step size when sweeping differencing order

- **adf_threshold** : float, default `0.05`
  - p-value threshold for Augmented Dickey-Fuller stationarity test

#### Feature Engineering

- **fourier_k_range** : tuple, default `(1, 3)`
  - Range of Fourier components to test: `(min_k, max_k)`

- **max_lag_candidates** : int, default `20`
  - Maximum number of lags to evaluate

- **pacf_significance** : float, default `0.05`
  - Significance level for partial autocorrelation selection

- **mi_threshold_ratio** : float, default `0.1`
  - Threshold for mutual information relative to maximum MI

- **granger_p_threshold** : float, default `0.05`
  - p-value threshold for Granger causality test

#### Cross-Validation

- **cv_min_train_size** : int, default `20`
  - Minimum training set size in cross-validation folds

- **cv_n_folds** : int, default `5`
  - Number of cross-validation folds

- **cv_strategy** : str, default `'time_series'`
  - Cross-validation strategy
  - Options: `'time_series'` (forward chaining), `'walk_forward'`

#### Model Selection

- **models** : list, default `['sarima', 'exponential_smoothing', 'prophet', 'regression']`
  - Models to train and ensemble
  - Options: `'sarima'`, `'exponential_smoothing'`, `'prophet'`, `'regression'`, `'neural_network'`

- **sarimax_p_range** : tuple, default `(0, 2)`
  - Range for SARIMA AR order: `(min_p, max_p)`

- **sarimax_q_range** : tuple, default `(0, 2)`
  - Range for SARIMA MA order: `(min_q, max_q)`

#### Ensemble Configuration

- **ensemble_method** : str, default `'optimal_weights'`
  - Method for combining model predictions
  - Options: `'optimal_weights'`, `'equal_weights'`, `'variance_weighted'`

- **ensemble_correlation_threshold** : float, default `0.95`
  - Remove models with correlation above this threshold to diversify ensemble

- **mcs_alpha** : float, default `0.05`
  - Significance level for Model Confidence Set filtering

#### Uncertainty Quantification

- **uncertainty_method** : str, default `'conformal'`
  - Method for prediction intervals
  - Options: `'conformal'`, `'quantile'`, `'bootstrap'`, `'parametric'`

- **bayesian** : bool, default `False`
  - Enable Bayesian inference

- **bayesian_priors** : dict, default `{}`
  - Prior specifications for Bayesian models
  - Example: `{'mean': 0.0, 'std': 1.0}`

- **bayesian_n_iter** : int, default `2000`
  - Number of MCMC iterations for Bayesian models

#### Diagnostics

- **ljung_box_lags** : int, default `20`
  - Number of lags for Ljung-Box autocorrelation test

- **ljung_box_alpha** : float, default `0.05`
  - Significance level for Ljung-Box test

- **shapiro_alpha** : float, default `0.05`
  - Significance level for Shapiro-Wilk normality test

- **breusch_pagan_alpha** : float, default `0.05`
  - Significance level for Breusch-Pagan heteroscedasticity test

- **arch_alpha** : float, default `0.05`
  - Significance level for ARCH volatility test

- **acf_lag1_threshold** : float, default `0.95`
  - Upper threshold for lag-1 autocorrelation (red flag if exceeded)

---

## DiagBoostResult

Result object containing forecast, metrics, diagnostics, and metadata.

```python
@dataclass
class DiagBoostResult
```

### Attributes

#### Forecast Output

- **forecast** : np.ndarray
  - Point forecast (mean prediction)
  - Shape: `(horizon,)`

- **lower_95** : np.ndarray
  - Lower bound of 95% prediction interval

- **upper_95** : np.ndarray
  - Upper bound of 95% prediction interval

- **lower_80** : np.ndarray
  - Lower bound of 80% prediction interval

- **upper_80** : np.ndarray
  - Upper bound of 80% prediction interval

#### Cross-Validation Metrics

- **cv_rmse** : float
  - Root Mean Squared Error from cross-validation

- **cv_mae** : float
  - Mean Absolute Error from cross-validation

- **cv_mase** : float
  - Mean Absolute Scaled Error from cross-validation

#### Preprocessing Details

- **transformation_selected** : str
  - Transformation applied to series ('log', 'box_cox', or 'none')

- **fractional_d** : float
  - Differencing order applied (0.0 to 1.0)

- **fourier_k** : int
  - Number of Fourier components selected

#### Feature Selection

- **selected_features** : list
  - Names of features selected during engineering

#### Tracking & Debugging

- **residual_grid** : pd.DataFrame
  - Detailed residuals and diagnostics for each iteration
  - Columns: `iteration`, `rmse`, `transformation`, `differencing`, `features`

- **iterations_log** : list
  - Log of all iterations with configurations and scores

#### Ensemble Details

- **ensemble_weights** : dict
  - Model names mapped to ensemble weights (normalized to sum to 1.0)
  - Example: `{'sarima': 0.4, 'exponential_smoothing': 0.35, 'prophet': 0.25}`

- **model_confidence_set** : list
  - Models included in the Model Confidence Set (MCS)
  - Subset of trained models that passed significance filtering

#### Series Profile

- **series_profile** : SeriesProfile
  - Metadata about the input series
  - Contains: trend, seasonality_strength, stationarity, outlier_count

#### Report

- **report** : str
  - Markdown-formatted summary of the forecasting architecture

### Methods

#### summary()

Print a formatted summary box to console.

```python
result.summary()
```

**Output:**
- Configuration summary
- Cross-validation metrics
- Selected transformations and features
- Ensemble composition

#### print_report()

Display detailed architecture report (HTML format).

```python
result.print_report()
```

**Output:**
- Complete forecasting pipeline configuration
- Model selection rationale
- Ensemble weights and MCS
- Full diagnostic test results

#### display_diagnostics()

Show interactive diagnostic grid (HTML).

```python
result.display_diagnostics()
```

**Displays:**
- Residual diagnostics heatmap
- Test p-values
- Autocorrelation plots
- Distribution analysis

#### plot_forecast()

Matplotlib forecast visualization.

```python
result.plot_forecast(figsize=(12, 6))
```

**Plots:**
- Original series and forecast
- 80% and 95% prediction intervals
- Training and test splits (if applicable)

#### plot_diagnostics()

Diagnostic heatmap showing test results.

```python
result.plot_diagnostics()
```

**Displays:**
- Ljung-Box autocorrelation test
- Shapiro-Wilk normality test
- Breusch-Pagan heteroscedasticity
- ARCH volatility test

#### plot_residuals()

Residual evolution across iterations.

```python
result.plot_residuals()
```

**Plots:**
- Residual RMSE per iteration
- Feature count per iteration
- Transformation effectiveness

---

## Key Standalone Functions

### profile_series()

Analyze a time series and extract key characteristics.

```python
from diagboost_ts import profile_series

profile = profile_series(y, freq='M', seasonal_period=12)
```

**Parameters:**
- **y** : np.ndarray
  - Input time series

- **freq** : str, default `'M'`
  - Time series frequency

- **seasonal_period** : int
  - Expected seasonal period (e.g., 12 for monthly data)

**Returns:**
- `SeriesProfile` object with attributes:
  - `trend` : str — `'increasing'`, `'decreasing'`, or `'stable'`
  - `seasonality_strength` : float — 0.0 to 1.0
  - `stationarity` : bool — Result of ADF test
  - `outlier_count` : int — Number of detected outliers

### run_diagnostic_battery()

Execute comprehensive diagnostic tests on residuals.

```python
from diagboost_ts import run_diagnostic_battery

diag_result = run_diagnostic_battery(
    residuals=residuals,
    exog=exog,
    config=config
)
```

**Parameters:**
- **residuals** : np.ndarray
  - Model residuals to test

- **exog** : pd.DataFrame, optional
  - Exogenous variables for Granger causality

- **config** : DiagBoostConfig
  - Configuration with diagnostic parameters

**Returns:**
- `DiagnosticBatteryResult` with attributes:
  - `ljung_box_pvalue` : float
  - `shapiro_pvalue` : float
  - `breusch_pagan_pvalue` : float
  - `arch_pvalue` : float
  - `granger_pvalues` : dict (per exog variable)

### conformal_interval()

Compute prediction interval width using conformal prediction.

```python
from diagboost_ts import conformal_interval

width = conformal_interval(residuals=residuals, coverage=0.95)
```

**Parameters:**
- **residuals** : np.ndarray
  - Fitted residuals from model

- **coverage** : float, default `0.95`
  - Desired coverage level (0.0 to 1.0)

**Returns:**
- `float` — Half-width of the prediction interval

**Example Usage:**
```python
lower = forecast - width
upper = forecast + width
```

### compute_mase()

Calculate Mean Absolute Scaled Error (MASE) metric.

```python
from diagboost_ts import compute_mase

mase = compute_mase(
    y_true=test_series,
    y_pred=forecast,
    seasonal_period=12,
    y_train=train_series
)
```

**Parameters:**
- **y_true** : np.ndarray
  - Actual values

- **y_pred** : np.ndarray
  - Predicted values

- **seasonal_period** : int
  - Seasonal period for naive baseline

- **y_train** : np.ndarray
  - Training series (for baseline computation)

**Returns:**
- `float` — MASE score (< 1.0 indicates better than seasonal naive)

---

## Common Usage Patterns

### Basic Forecast

```python
import numpy as np
from diagboost_ts import DiagBoostTS

# Load data
y = np.array([100, 105, 110, 115, 120, ...])

# Create and fit model
model = DiagBoostTS(y, freq='M', config='quick')
result = model.fit(horizon=12)

# Access forecast
print(result.forecast)
print(result.lower_95, result.upper_95)
```

### Custom Configuration

```python
from diagboost_ts import DiagBoostTS, DiagBoostConfig

config = DiagBoostConfig(
    horizon=24,
    freq='M',
    max_iterations=15,
    models=['sarima', 'prophet'],
    ensemble_method='optimal_weights'
)

model = DiagBoostTS(y, config=config)
result = model.fit()
```

### With Exogenous Variables

```python
import pandas as pd
from diagboost_ts import DiagBoostTS

exog = pd.DataFrame({
    'temperature': [...],
    'promotion': [...]
})

model = DiagBoostTS(y, freq='D', exog=exog)
result = model.fit(horizon=30)
```

### Visualization & Diagnostics

```python
# View forecast
result.plot_forecast(figsize=(14, 7))

# Display diagnostic test results
result.plot_diagnostics()

# Print summary
result.summary()

# View full report
result.print_report()
```

---

## Data Types

### SeriesProfile

Metadata object returned by `profile_series()`.

**Attributes:**
- `trend` : str
- `seasonality_strength` : float
- `stationarity` : bool
- `outlier_count` : int

### DiagnosticBatteryResult

Results from `run_diagnostic_battery()`.

**Attributes:**
- `ljung_box_pvalue` : float
- `shapiro_pvalue` : float
- `breusch_pagan_pvalue` : float
- `arch_pvalue` : float
- `granger_pvalues` : dict[str, float]

---

## Error Handling

DiagBoostTS uses standard Python exceptions:

- **ValueError** — Invalid parameters or incompatible data
- **RuntimeError** — Pipeline execution errors
- **ImportError** — Missing optional dependencies

Example:
```python
try:
    result = model.fit(horizon=12)
except ValueError as e:
    print(f"Configuration error: {e}")
```

---

## Glossary

- **MASE** — Mean Absolute Scaled Error; normalized metric comparing to seasonal naive baseline
- **MCS** — Model Confidence Set; subset of top-performing models after significance filtering
- **Fractional Differencing** — Non-integer differencing order to achieve stationarity
- **Conformal Prediction** — Distribution-free uncertainty quantification method
- **Ensemble** — Combined predictions from multiple models with learned weights

