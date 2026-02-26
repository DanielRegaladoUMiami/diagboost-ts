# DiagBoostTS Architecture Documentation

DiagBoostTS is an iterative diagnostic boosting library for time series forecasting. It implements a sophisticated 10-phase pipeline that automatically diagnoses, corrects, and validates forecasting models through continuous residual analysis and statistical testing.

## Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│  Phase 0: Series Profiling                                             │
│  ├─ STL Decomposition (trend/seasonal strength)                         │
│  ├─ Stationarity Tests (ADF, KPSS)                                      │
│  ├─ Outlier Detection (IQR)                                             │
│  └─ Output: SeriesProfile                                              │
│                │                                                        │
├────────────────┴────────────────────────────────────────────────────────┤
│                                                                         │
│  Phase 1: Transformation & Differencing                                 │
│  ├─ Grid Search: {identity, log, sqrt, Box-Cox, Yeo-Johnson}           │
│  ├─ CV Selection by RMSE                                                │
│  ├─ Fractional Differencing for Stationarity                            │
│  └─ Output: Transformed Series + Transformation Pipeline               │
│                │                                                        │
├────────────────┴────────────────────────────────────────────────────────┤
│                                                                         │
│  Phase 2: Feature Engineering                                           │
│  ├─ Fourier Terms (seasonal periodicity)                                │
│  ├─ Lag Selection (PACF + MI)                                           │
│  ├─ Exogenous Variables                                                 │
│  └─ Output: Feature Matrix + Selection Metadata                        │
│                │                                                        │
├────────────────┴────────────────────────────────────────────────────────┤
│                                                                         │
│  Phase 3: Cross-Validation Setup                                        │
│  ├─ Temporal Fold Generation                                            │
│  ├─ Expanding / Sliding Windows                                         │
│  └─ Output: Fold Indices (no future leakage)                           │
│                │                                                        │
├────────────────┴────────────────────────────────────────────────────────┤
│                                                                         │
│  Phases 4-6: Model Training + Diagnostic Loop                           │
│  │                                                                      │
│  ├─ Phase 4: SARIMAX Training & Diagnosis                               │
│  ├─ Phase 5: Prophet Training & Diagnosis                               │
│  ├─ Phase 6: BSTS Training & Diagnosis                                  │
│  │                                                                      │
│  For Each Model → For Each CV Fold:                                    │
│  ├─ Train on fold window                                                │
│  ├─ Predict on validation window                                        │
│  ├─ Compute metrics (RMSE, MAE, MASE)                                   │
│  │                                                                      │
│  ├─► DIAGNOSTIC CORRECTION LOOP ◄─────────┐                            │
│  │   ├─ Run 7 residual tests               │                            │
│  │   ├─ If all pass → exit loop ✓          │                            │
│  │   ├─ Get correction action              │                            │
│  │   ├─ Apply (AR, GARCH, feature, etc.)   │                            │
│  │   └─ Recompute & re-diagnose ────────────┘                           │
│  │                                                                      │
│  └─ Output: ResidualGrid (all iterations logged)                       │
│                │                                                        │
├────────────────┴────────────────────────────────────────────────────────┤
│                                                                         │
│  Phase 7: Ensemble Construction                                         │
│  ├─ Compute pairwise residual correlation                               │
│  ├─ Model Confidence Set selection                                      │
│  ├─ Inverse-RMSE weighting (if ensemble)                                │
│  └─ Output: Ensemble weights or single model selection                 │
│                │                                                        │
├────────────────┴────────────────────────────────────────────────────────┤
│                                                                         │
│  Phase 8: Uncertainty Quantification                                    │
│  ├─ Collect out-of-fold residuals                                       │
│  ├─ Conformal prediction intervals                                      │
│  ├─ Horizon scaling                                                     │
│  └─ Output: Prediction intervals                                       │
│                │                                                        │
├────────────────┴────────────────────────────────────────────────────────┤
│                                                                         │
│  Phase 9: Bayesian Layer (Optional)                                     │
│  ├─ BSTS with structural decomposition                                  │
│  ├─ Backend: {PyMC, NumPyro, fallback}                                  │
│  └─ Output: Posterior samples / credible intervals                     │
│                │                                                        │
├────────────────┴────────────────────────────────────────────────────────┤
│                                                                         │
│  Phase 10: Final Forecast & Report                                      │
│  ├─ Retrain on full data                                                │
│  ├─ Generate weighted ensemble forecast                                 │
│  ├─ Apply prediction intervals                                          │
│  ├─ Generate audit trail report                                         │
│  └─ Output: DiagBoostResult                                            │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Phase 0: Series Profiling

**Purpose:** Analyze the input time series to understand its statistical properties and patterns.

### Computations

1. **STL Decomposition:** Separates trend, seasonal, and residual components
   - Calculates trend strength: `1 - Var(residual) / Var(trend + residual)`
   - Calculates seasonal strength: `1 - Var(residual) / Var(seasonal + residual)`
   - Range: [0, 1] where 1 = very strong, 0 = very weak

2. **Stationarity Tests:**
   - ADF (Augmented Dickey-Fuller): Tests null hypothesis of unit root
   - KPSS (Kwiatkowski-Phillips-Schmidt-Shin): Tests null hypothesis of stationarity
   - Interpretation: Non-stationary series require differencing

3. **Outlier Detection:** IQR method
   - Identifies points beyond Q1 - 1.5×IQR or Q3 + 1.5×IQR
   - Flags extreme values for investigation

4. **Summary Statistics:**
   - Mean, standard deviation, skewness, kurtosis

### SeriesProfile Output Dataclass

```python
@dataclass
class SeriesProfile:
    n: int                                  # Series length
    mean: float                             # Mean value
    std: float                              # Standard deviation
    skewness: float                         # Skewness coefficient
    kurtosis: float                         # Excess kurtosis
    trend_strength: float                   # [0, 1]
    seasonal_strength: float                # [0, 1]
    stationarity_interpretation: str        # e.g., "Non-stationary, trend-dominated"
    n_outliers_iqr: int                     # Count of outliers
    decomposition: Dict[str, np.ndarray]    # {"trend": ..., "seasonal": ..., "residual": ...}
```

### Usage Example

```python
from diagboost import DiagBoost, Phase0Profiler

# Initialize series profiler
profiler = Phase0Profiler()

# Profile a time series
import numpy as np
series = np.array([100, 102, 101, 105, 107, 110, 109, 112, ...])

profile = profiler.analyze(series)

print(f"Trend Strength: {profile.trend_strength:.3f}")
print(f"Seasonal Strength: {profile.seasonal_strength:.3f}")
print(f"Stationarity: {profile.stationarity_interpretation}")
print(f"Outliers Detected: {profile.n_outliers_iqr}")

# Access decomposition
trend = profile.decomposition['trend']
seasonal = profile.decomposition['seasonal']
residual = profile.decomposition['residual']
```

---

## Phase 1: Transformation & Differencing

**Purpose:** Stabilize variance and achieve stationarity, improving model performance and interpretability.

### Transformation Search

Evaluates 5 transformations across a naive 3-fold cross-validation:

| Transformation | Formula | Use Case |
|---|---|---|
| Identity | y | No transformation needed |
| Log | log(y) | Right-skewed data, multiplicative seasonality |
| Square Root | sqrt(y) | Moderate skew |
| Box-Cox | λ-optimized power transform | Optimal variance stabilization |
| Yeo-Johnson | Handles negative values | Right-skewed with negatives |

Selection criterion: Minimum RMSE on validation folds (evaluated in original scale).

### Fractional Differencing

- Uses ADF test with `regression='ct'` (constant + trend)
- Finds minimum fractional d ∈ {0, 0.05, 0.1, ..., 1.0}
- Preserves memory vs. eliminates non-stationarity trade-off

### Output

```python
@dataclass
class TransformationPipeline:
    transformation_name: str                # "log", "box_cox", etc.
    transformation_params: Dict             # {"lambda": 0.5} for Box-Cox
    differencing_order: float               # e.g., 0.3 for fractional d
    adf_statistic: float                    # After differencing
    adf_pvalue: float                       # Should be < 0.05
    rmse_cv_original: float                 # CV RMSE in original scale
```

### Usage Example

```python
from diagboost import Phase1Transformer

transformer = Phase1Transformer(
    transformations=['identity', 'log', 'box_cox', 'yeo_johnson'],
    n_cv_folds=3,
    fourier_periods=[12, 52]  # Seasonal periods
)

# Transform series
series = np.array([100, 102, 101, 105, ...])

transformed_series, pipeline = transformer.fit_transform(series)

print(f"Transformation: {pipeline.transformation_name}")
print(f"Differencing Order: {pipeline.differencing_order}")
print(f"ADF p-value: {pipeline.adf_pvalue:.4f}")
print(f"CV RMSE: {pipeline.rmse_cv_original:.3f}")

# Apply to new data
new_transformed = transformer.transform(new_series)

# Inverse transform predictions
predictions = transformer.inverse_transform(forecast_values)
```

---

## Phase 2: Feature Engineering

**Purpose:** Extract relevant features that capture temporal patterns and dependencies.

### Components

#### 2.1 Fourier Seasonal Terms

Captures seasonal patterns using harmonic regression:

$$x_{t,k} = \sin\left(\frac{2\pi kt}{m}\right), \quad y_{t,k} = \cos\left(\frac{2\pi kt}{m}\right)$$

where:
- k = 1, 2, ..., K (harmonic pairs)
- m = seasonal period (e.g., 12 for monthly)
- K selected via CV across `fourier_k_range`

**Example:** For m=12 (monthly seasonality), K=4 generates 8 features (4 sin + 4 cos).

#### 2.2 Lag Feature Selection

Uses a two-stage process:

1. **PACF Significance:** Identify lags where autocorrelation exceeds threshold
2. **Mutual Information:** Measure predictive power of each lag
3. **Selection:** Combine both to select optimal lags

#### 2.3 Exogenous Variables

Optional external features (e.g., temperature, price, holidays).

#### 2.4 Residual-Driven Feature Discovery

Analyzes residuals from baseline models to identify missing patterns.

### FeatureMatrix Output

```python
@dataclass
class FeatureMatrix:
    X: np.ndarray                          # Shape (n_samples, n_features)
    feature_names: List[str]               # ["lag_1", "fourier_sin_1", ...]
    fourier_k_selected: int                # Optimal K chosen
    lag_features: List[int]                # [1, 2, 7, 12]
    exog_features: Optional[np.ndarray]    # External variables
    selection_metadata: Dict               # CV scores, MI values, etc.
```

### Usage Example

```python
from diagboost import Phase2FeatureEngineer

engineer = Phase2FeatureEngineer(
    fourier_k_range=range(1, 7),
    seasonal_periods=[12],
    max_lags=20,
    mi_threshold=0.01
)

# Generate features
X, feature_info = engineer.fit_transform(
    series=transformed_series,
    exog_data=temperature_data  # Optional
)

print(f"Feature Matrix Shape: {X.shape}")
print(f"Fourier K Selected: {feature_info.fourier_k_selected}")
print(f"Lag Features: {feature_info.lag_features}")
print(f"Feature Names:\n{feature_info.feature_names}")

# Access selection details
print(f"\nCV Scores:\n{feature_info.selection_metadata['cv_scores']}")
print(f"Mutual Information:\n{feature_info.selection_metadata['mi_scores']}")
```

---

## Phase 3: Cross-Validation Setup

**Purpose:** Create temporally-ordered folds to avoid future leakage and ensure robust model evaluation.

### Fold Types

#### Expanding Window (Default)
```
Training windows grow over time:
Fold 1: [0-100]        | Validation: [101-125]
Fold 2: [0-125]        | Validation: [126-150]
Fold 3: [0-150]        | Validation: [151-175]
```

Use when: Limited data, want maximum training data per fold

#### Sliding Window
```
Training windows maintain fixed size:
Fold 1: [0-100]        | Validation: [101-125]
Fold 2: [25-125]       | Validation: [126-150]
Fold 3: [50-150]       | Validation: [151-175]
```

Use when: Avoiding temporal distribution shift

### Constraints

- **Min train size:** Configurable (default: 40% of data)
- **Min validation size:** Configurable (default: 10% of data)
- **No future leakage:** All training data temporally precedes validation data

### CVFolds Output

```python
@dataclass
class CVFolds:
    folds: List[Tuple[np.ndarray, np.ndarray]]  # [(train_idx, val_idx), ...]
    n_folds: int
    fold_type: str                              # "expanding" or "sliding"
    min_train_size: int
    min_val_size: int
```

### Usage Example

```python
from diagboost import Phase3CVGenerator

cv_gen = Phase3CVGenerator(
    fold_type='expanding',
    n_folds=5,
    min_train_size=int(0.4 * len(series)),
    min_val_size=int(0.1 * len(series))
)

cv_folds = cv_gen.generate_folds(len(series))

for fold_idx, (train_idx, val_idx) in enumerate(cv_folds.folds):
    print(f"Fold {fold_idx}:")
    print(f"  Train size: {len(train_idx)} (indices {train_idx[0]}-{train_idx[-1]})")
    print(f"  Val size: {len(val_idx)} (indices {val_idx[0]}-{val_idx[-1]})")

    # Use indices to split data
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
```

---

## Phases 4-6: Model Training + Diagnostic-Correction Loop

**Purpose:** Fit multiple forecasting models and iteratively diagnose and correct residual issues.

### Overview

For each of **3 models** (SARIMAX, Prophet, BSTS):
- For each of **n CV folds**:
  - Fit model on training window
  - Predict on validation window
  - Compute metrics
  - **Enter diagnostic loop:** Test residuals, apply corrections, re-fit
  - Log all iterations to ResidualGrid

### Phase 4: SARIMAX Training & Diagnosis

ARIMA with exogenous regressors and seasonal components.

```python
from diagboost import Phase4SARIMAXTrainer

trainer = Phase4SARIMAXTrainer(
    order_range=(0, 2),          # (p, d, q) ranges
    seasonal_range=(0, 1),       # (P, D, Q) ranges
    seasonal_period=12
)

# For each CV fold:
model_fit = trainer.fit(
    y_train=y_train,
    X_train=X_train,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 12)
)

# Make prediction
y_pred = model_fit.get_forecast(
    steps=len(y_val),
    exog=X_val
).predicted_mean

# Compute metrics
rmse = np.sqrt(np.mean((y_pred - y_val) ** 2))
mae = np.mean(np.abs(y_pred - y_val))

residuals = y_val - y_pred
```

### Phase 5: Prophet Training & Diagnosis

Facebook's robust forecasting model.

```python
from diagboost import Phase5ProphetTrainer

trainer = Phase5ProphetTrainer(
    seasonality_mode='additive',
    interval_width=0.95
)

# Prepare Prophet dataframe
df_train = pd.DataFrame({
    'ds': pd.date_range(start='2020-01-01', periods=len(y_train)),
    'y': y_train
})

# Add regressors
for col in X_train.columns:
    df_train[col] = X_train[col].values

model = trainer.fit(df_train)

# Predict
df_future = pd.DataFrame({
    'ds': pd.date_range(start=df_train['ds'].max(), periods=len(y_val), freq='D')
})
for col in X_val.columns:
    df_future[col] = X_val[col].values

forecast = model.predict(df_future)
y_pred = forecast['yhat'].values

residuals = y_val - y_pred
```

### Phase 6: BSTS Training & Diagnosis

Bayesian Structural Time Series.

```python
from diagboost import Phase6BSTSTrainer

trainer = Phase6BSTSTrainer(
    include_level=True,
    include_trend=True,
    include_seasonal=True,
    seasonal_period=12
)

model_fit = trainer.fit(
    y_train=y_train,
    X_train=X_train,
    niter=1000
)

y_pred = model_fit.predict(X_val)

residuals = y_val - y_pred
```

### The Diagnostic-Correction Loop

Once residuals are computed, enter the diagnostic loop:

```
┌─────────────────────────────┐
│  Run 7 Residual Tests       │
│  1. Ljung-Box (autocorr)    │
│  2. Shapiro-Wilk (normality)│
│  3. ARCH (heteroscedacity)  │
│  4. Jarque-Bera (normality) │
│  5. ADF (non-stationarity)  │
│  6. Mean-zero (bias)        │
│  7. Variance stability      │
└──────────────┬──────────────┘
               │
        ┌──────┴──────┐
        │             │
   All Pass?     Get Priority Action
        │             │
       ✓          Apply Correction:
       │          • Add AR term
    EXIT         • Add GARCH model
               • Engineer new feature
               • Remove outlier
               • Adjust seasonal
               • Change model
               └──┬──────────┘
                  │
            Recompute Forecast
                  │
                  └─────────┐
                            │
                    (loop back)
```

### ResidualGrid Output

```python
@dataclass
class ResidualIteration:
    iteration: int
    correction_applied: str              # "ar_order_2", "garch", etc.
    test_results: Dict[str, bool]        # {"ljung_box": True, ...}
    test_pvalues: Dict[str, float]
    residuals: np.ndarray
    forecast_with_correction: np.ndarray
    metrics: Dict[str, float]            # {"rmse": 0.15, "mae": 0.12}

@dataclass
class ResidualGrid:
    model_name: str                      # "sarimax", "prophet", "bsts"
    fold_idx: int
    iterations: List[ResidualIteration]
    final_rmse: float
    final_mae: float
    final_mase: float
    converged: bool
    n_iterations: int
```

### Usage Example: Full Diagnostic Loop

```python
from diagboost import DiagnosticsEngine

diagnostics = DiagnosticsEngine(
    test_names=['ljung_box', 'shapiro_wilk', 'arch', 'mean_zero'],
    max_iterations=10,
    convergence_threshold=5  # All tests must pass
)

# Run diagnostic loop
residual_grid = diagnostics.run_loop(
    residuals=residuals,
    y_true=y_val,
    y_pred=y_pred,
    X=X_val,
    model_name='sarimax'
)

# Inspect iterations
for iteration in residual_grid.iterations:
    print(f"Iteration {iteration.iteration}:")
    print(f"  Correction: {iteration.correction_applied}")
    print(f"  Test Results: {iteration.test_results}")
    print(f"  RMSE: {iteration.metrics['rmse']:.4f}")

print(f"\nFinal RMSE: {residual_grid.final_rmse:.4f}")
print(f"Converged: {residual_grid.converged}")
print(f"Iterations: {residual_grid.n_iterations}")
```

---

## Phase 7: Ensemble Construction

**Purpose:** Combine multiple models intelligently based on correlation and performance.

### Algorithm

1. **Compute pairwise residual correlation** between all models across all CV folds
2. **Assess correlation:**
   - If correlation < threshold (e.g., 0.7) → models are diverse → **use ensemble**
   - If correlation ≥ threshold → models are redundant → **use single best**
3. **Apply Model Confidence Set (MCS):**
   - Removes statistically inferior models via Hansen's procedure
   - Keeps Pareto-optimal set of models
4. **Weight ensemble:**
   - Inverse-RMSE weighting: $w_i = \frac{1/\text{RMSE}_i}{\sum_j 1/\text{RMSE}_j}$

### EnsembleResult Output

```python
@dataclass
class EnsembleResult:
    ensemble_type: str                  # "inverse_rmse", "single_best"
    models_included: List[str]          # ["sarimax", "prophet"]
    weights: Dict[str, float]           # {"sarimax": 0.6, "prophet": 0.4}
    residual_correlation: np.ndarray    # Pairwise correlation matrix
    mcs_selected: List[str]             # Models passing MCS
    ensemble_rmse_cv: float             # CV RMSE of ensemble
```

### Usage Example

```python
from diagboost import Phase7Ensemble

ensemble_builder = Phase7Ensemble(
    correlation_threshold=0.7,
    apply_mcs=True,
    mcs_confidence=0.95
)

# Combine results from all models/folds
ensemble_result = ensemble_builder.fit(
    residual_grids=[sarimax_grid, prophet_grid, bsts_grid],
    cv_predictions={
        'sarimax': y_pred_sarimax,
        'prophet': y_pred_prophet,
        'bsts': y_pred_bsts
    }
)

print(f"Ensemble Type: {ensemble_result.ensemble_type}")
print(f"Models Included: {ensemble_result.models_included}")
print(f"Weights: {ensemble_result.weights}")
print(f"\nResidual Correlation:\n{ensemble_result.residual_correlation}")
print(f"Ensemble CV RMSE: {ensemble_result.ensemble_rmse_cv:.4f}")

# Generate ensemble forecast
ensemble_pred = (
    ensemble_result.weights['sarimax'] * y_pred_sarimax +
    ensemble_result.weights['prophet'] * y_pred_prophet +
    ensemble_result.weights['bsts'] * y_pred_bsts
)
```

---

## Phase 8: Uncertainty Quantification

**Purpose:** Quantify prediction uncertainty using conformal prediction and horizon scaling.

### Method

1. **Collect out-of-fold residuals** from all CV folds
2. **Compute empirical quantiles:**
   - Lower bound (α/2): Percentile of negative residuals
   - Upper bound (1 - α/2): Percentile of positive residuals
3. **Apply horizon scaling:** Uncertainty grows with forecast distance
   - $\text{width}_h = \text{width}_1 \times \sqrt{h}$ or custom function

### PredictionIntervals Output

```python
@dataclass
class PredictionIntervals:
    point_forecast: np.ndarray
    lower_bound: np.ndarray             # h-step ahead intervals
    upper_bound: np.ndarray
    interval_width: np.ndarray
    confidence_level: float             # e.g., 0.95
    coverage_empirical: float           # Validation coverage
    method: str                         # "conformal", "bayesian"
```

### Usage Example

```python
from diagboost import Phase8UncertaintyQuantifier

uq = Phase8UncertaintyQuantifier(
    confidence_level=0.95,
    method='conformal',
    horizon_scaling='sqrt'
)

# Fit with out-of-fold residuals
intervals = uq.fit(
    ensemble_pred=ensemble_pred,
    residuals=all_residuals,  # From all CV folds
    horizon=12  # Forecast horizon
)

print(f"Point Forecast: {intervals.point_forecast}")
print(f"Lower (95%): {intervals.lower_bound}")
print(f"Upper (95%): {intervals.upper_bound}")
print(f"Empirical Coverage: {intervals.coverage_empirical:.2%}")

# Plot with intervals
import matplotlib.pyplot as plt
plt.plot(intervals.point_forecast, label='Forecast')
plt.fill_between(
    range(len(intervals.point_forecast)),
    intervals.lower_bound,
    intervals.upper_bound,
    alpha=0.3,
    label='95% Prediction Interval'
)
plt.legend()
plt.show()
```

---

## Phase 9: Bayesian Layer (Optional)

**Purpose:** Add Bayesian uncertainty quantification with flexible backend support.

### Components

1. **BSTS Model:** Structural time series with decomposition
   - Level (local mean)
   - Trend (local slope)
   - Seasonal (periodic component)
   - Regression (exogenous variables)

2. **Inference Backends:**
   - **PyMC:** Full probabilistic programming (default if available)
   - **NumPyro:** Scalable inference with JAX
   - **Fallback:** Variational inference or Laplace approximation

3. **Output:** Posterior samples for credible intervals and Bayesian model averaging

### BayesianResult Output

```python
@dataclass
class BayesianResult:
    posterior_samples: Dict[str, np.ndarray]  # {"level": (4000, n), ...}
    posterior_mean: Dict[str, np.ndarray]
    posterior_std: Dict[str, np.ndarray]
    credible_intervals: Dict[str, Tuple[float, float]]
    forecast_samples: np.ndarray              # Shape (n_samples, horizon)
    forecast_mean: np.ndarray
    forecast_credible: Tuple[np.ndarray, np.ndarray]  # (lower, upper)
    backend: str                              # "pymc", "numpyro", "fallback"
```

### Usage Example

```python
from diagboost import Phase9Bayesian

bayesian_layer = Phase9Bayesian(
    backend='pymc',  # or 'numpyro', 'fallback'
    tuning_draws=1000,
    posterior_draws=2000
)

# Fit Bayesian model
bayes_result = bayesian_layer.fit(
    y=y,
    X=X,
    include_level=True,
    include_trend=True,
    include_seasonal=True,
    seasonal_period=12
)

# Inspect posterior
print(f"Level posterior mean: {bayes_result.posterior_mean['level'].mean():.3f}")
print(f"Level posterior std: {bayes_result.posterior_std['level'].mean():.3f}")

# Generate forecast
forecast_samples = bayes_result.forecast_samples
print(f"Forecast median: {np.median(forecast_samples, axis=0)}")
print(f"Forecast 95% CI: {bayes_result.forecast_credible}")

# Posterior predictive plot
import matplotlib.pyplot as plt
for sample in forecast_samples[:100]:
    plt.plot(sample, alpha=0.1, color='blue')
plt.plot(np.median(forecast_samples, axis=0), color='red', linewidth=2, label='Median')
plt.legend()
plt.show()
```

---

## Phase 10: Final Forecast & Report

**Purpose:** Generate final forecast with full audit trail and comprehensive reporting.

### Steps

1. **Retrain all models on full data** using optimal parameters
2. **Generate weighted ensemble forecast** using Phase 7 weights
3. **Apply prediction intervals** from Phase 8
4. **Integrate Bayesian uncertainty** if Phase 9 was run
5. **Generate architecture report** with full audit trail
6. **Return DiagBoostResult** with all outputs

### DiagBoostResult Output

```python
@dataclass
class DiagBoostResult:
    # Forecasts
    point_forecast: np.ndarray              # Ensemble predictions
    lower_bound: np.ndarray                 # Prediction interval lower
    upper_bound: np.ndarray                 # Prediction interval upper

    # Individual model forecasts
    individual_forecasts: Dict[str, np.ndarray]  # {"sarimax": ..., ...}
    ensemble_weights: Dict[str, float]

    # Bayesian results (optional)
    bayesian_forecast: Optional[np.ndarray]
    bayesian_credible: Optional[Tuple[np.ndarray, np.ndarray]]

    # Metrics & diagnostics
    cv_metrics: Dict[str, Dict[str, float]]  # {"sarimax": {"rmse": 0.15, ...}, ...}
    residual_grids: List[ResidualGrid]
    ensemble_result: EnsembleResult

    # Architecture details
    series_profile: SeriesProfile
    transformation_pipeline: TransformationPipeline
    feature_matrix: FeatureMatrix
    cv_folds: CVFolds

    # Report
    architecture_report: ArchitectureReport

    # Metadata
    fit_time_seconds: float
    model_hash: str                         # For reproducibility
```

### ArchitectureReport Output

```python
@dataclass
class ArchitectureReport:
    timestamp: str
    series_length: int
    forecast_horizon: int

    phase_0_profile: SeriesProfile
    phase_1_transformation: str             # "box_cox with d=0.3"
    phase_2_features: List[str]
    phase_3_cv_strategy: str                # "expanding, 5 folds"
    phase_4_sarimax_summary: str            # Best order, key metrics
    phase_5_prophet_summary: str
    phase_6_bsts_summary: str
    phase_7_ensemble_summary: str
    phase_8_uncertainty_summary: str
    phase_9_bayesian_summary: Optional[str]
    phase_10_final_forecast: str

    diagnostic_actions_taken: List[str]     # Full audit trail

    def to_markdown(self) -> str:
        """Export report as markdown documentation"""
        pass
```

### Usage Example

```python
from diagboost import DiagBoost

# Initialize and run full pipeline
diagboost = DiagBoost(
    phases_to_run=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    verbose=True,
    random_state=42
)

# Fit model
result = diagboost.fit(
    y=sales_series,
    X_exog=exogenous_variables,  # Optional
    forecast_horizon=12
)

# Access results
print("="*60)
print("DIAGBOOST FINAL RESULTS")
print("="*60)

print(f"\nPoint Forecast (next 12 months):")
print(result.point_forecast)

print(f"\n95% Prediction Interval:")
print(f"Lower: {result.lower_bound}")
print(f"Upper: {result.upper_bound}")

print(f"\nEnsemble Composition:")
for model, weight in result.ensemble_weights.items():
    print(f"  {model}: {weight:.1%}")

print(f"\nCV Performance Summary:")
for model, metrics in result.cv_metrics.items():
    print(f"\n{model.upper()}:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")

print(f"\nSeries Profile:")
print(f"  Trend Strength: {result.series_profile.trend_strength:.3f}")
print(f"  Seasonal Strength: {result.series_profile.seasonal_strength:.3f}")
print(f"  Outliers: {result.series_profile.n_outliers_iqr}")

print(f"\nTransformation Applied: {result.transformation_pipeline.transformation_name}")
print(f"Differencing Order: {result.transformation_pipeline.differencing_order}")

print(f"\nFit Time: {result.fit_time_seconds:.2f} seconds")

# Export comprehensive report
print("\n" + "="*60)
print("ARCHITECTURE REPORT")
print("="*60)
print(result.architecture_report.to_markdown())

# Generate forecast on new data
y_future = diagboost.forecast(
    steps=24,
    X_exog_future=future_exog_vars  # Optional
)
```

---

## End-to-End Example

```python
import numpy as np
import pandas as pd
from diagboost import DiagBoost

# 1. Load or create time series data
np.random.seed(42)
t = np.arange(0, 200)
trend = 0.05 * t
seasonality = 10 * np.sin(2 * np.pi * t / 12)
noise = np.random.normal(0, 2, 200)
y = 100 + trend + seasonality + noise

# 2. Optional: Add exogenous variables
X_exog = pd.DataFrame({
    'holiday': np.random.binomial(1, 0.1, 200),
    'promo': np.random.binomial(1, 0.05, 200)
})

# 3. Initialize DiagBoost
diagboost = DiagBoost(
    phases_to_run=[0, 1, 2, 3, 4, 5, 6, 7, 8],  # Skip Phase 9 (Bayesian)
    n_cv_folds=5,
    max_diagnostic_iterations=10,
    verbose=True
)

# 4. Fit model
result = diagboost.fit(
    y=y,
    X_exog=X_exog,
    forecast_horizon=12
)

# 5. Generate forecast
forecast = result.point_forecast
lower_ci = result.lower_bound
upper_ci = result.upper_bound

# 6. Visualize results
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
plt.plot(range(len(y)), y, label='Historical', color='black')
plt.plot(
    range(len(y), len(y) + len(forecast)),
    forecast,
    label='Forecast',
    color='blue',
    linewidth=2
)
plt.fill_between(
    range(len(y), len(y) + len(forecast)),
    lower_ci,
    upper_ci,
    alpha=0.3,
    color='blue',
    label='95% Prediction Interval'
)
plt.legend()
plt.xlabel('Time')
plt.ylabel('Value')
plt.title('DiagBoost Forecast with Prediction Intervals')
plt.grid(True, alpha=0.3)
plt.show()

# 7. Access detailed results
print(f"Ensemble Models: {list(result.ensemble_weights.keys())}")
print(f"Best Transformation: {result.transformation_pipeline.transformation_name}")
print(f"Features Used: {result.feature_matrix.feature_names}")
```

---

## Configuration & Hyperparameters

Key hyperparameters across phases:

```python
diagboost = DiagBoost(
    # Phase 0: Profiling
    stl_period=12,                         # Seasonal period for STL

    # Phase 1: Transformation
    transformations=['identity', 'log', 'box_cox', 'yeo_johnson'],
    differencing_d_range=np.arange(0, 1.05, 0.05),

    # Phase 2: Feature Engineering
    fourier_k_range=range(1, 7),
    max_lags=20,
    mi_threshold=0.01,

    # Phase 3: Cross-validation
    n_cv_folds=5,
    fold_type='expanding',  # or 'sliding'
    min_train_size_pct=0.4,

    # Phase 4-6: Models
    sarimax_order_range=((0, 2), (0, 2), (0, 2)),  # (p, d, q)
    sarimax_seasonal_range=((0, 1), (0, 1), (0, 1), 12),
    max_diagnostic_iterations=10,

    # Phase 7: Ensemble
    ensemble_correlation_threshold=0.7,
    apply_mcs=True,

    # Phase 8: Uncertainty
    confidence_level=0.95,
    horizon_scaling='sqrt',

    # Phase 9: Bayesian (optional)
    bayesian_backend='pymc',  # or 'numpyro', 'fallback'

    # General
    verbose=True,
    random_state=42
)
```

---

## Key Design Principles

1. **Iterative Diagnostics:** Residuals guide model improvements; diagnostic loop ensures white noise
2. **No Future Leakage:** Strict temporal ordering in CV; no information from future used
3. **Multi-Model Ensemble:** Combines diverse approaches (SARIMAX, Prophet, BSTS)
4. **Uncertainty Quantification:** Conformal intervals + optional Bayesian layers
5. **Reproducibility:** Hash-based model versioning and seed control
6. **Transparency:** Full audit trail from data profiling through final forecast

---

## References

- STL Decomposition: Cleveland et al. (1990)
- Fractional Differencing: López de Prado (2018)
- Conformal Prediction: Vovk et al. (2005)
- Model Confidence Set: Hansen & Lunde (2011)
- BSTS: Scott & Varian (2014)

