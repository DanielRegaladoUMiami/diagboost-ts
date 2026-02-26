<div align="center">

# DiagBoostTS

### Iterative Diagnostic Boosting for Time Series Forecasting

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-1.0.0-orange.svg)](CHANGELOG.md)

*Diagnose. Correct. Iterate. Report.*

</div>

---

## What is DiagBoostTS?

DiagBoostTS applies the gradient boosting principle to time series forecasting. Instead of manually tuning a single model, DiagBoostTS **iteratively diagnoses** what's wrong with the residuals, **applies targeted corrections**, and **accumulates** improvements until the residuals resemble white noise — or until no further statistical improvement can be made.

```
Final Forecast = Base Model + Correction₁ + Correction₂ + ... + Correctionₙ
```

Think of it as **XGBoost for time series residuals**: each "tree" is a statistically-motivated correction that addresses a specific diagnostic failure (autocorrelation, heteroscedasticity, non-stationarity, etc.), and the algorithm stops when the residuals pass all statistical tests.

Every decision is logged. Every correction is auditable. No black boxes.

---

## Quick Start

```python
import numpy as np
from diagboost_ts import DiagBoostTS

y = np.array([...])  # your time series

engine = DiagBoostTS(y, freq='M', config='quick')
result = engine.fit(horizon=12)
result.summary()
```

Output:
```
╔══════════════════════════════════════════════════════════════╗
║           DiagBoostTS — Results Summary                     ║
╠══════════════════════════════════════════════════════════════╣
║  Transform: identity     │ Frac.d: 0.0000                  ║
║  Fourier K: 2            │ Features: 3                     ║
║  Models: 1               │ Iterations: 16                  ║
╠══════════════════════════════════════════════════════════════╣
║  RMSE     14.9568                                          ║
║  MAE      12.4446                                          ║
║  MASE      0.4178    ★★★★★  EXCEPTIONAL                   ║
║  ▲ Beats naive baseline by 58.2%                           ║
╚══════════════════════════════════════════════════════════════╝
```

---

## The 10-Phase Pipeline

DiagBoostTS runs a fully automated pipeline that takes raw time series data through 10 phases:

```
┌─────────────────────────────────────────────────────────────────┐
│                    RAW TIME SERIES INPUT                        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
              ┌────────────▼────────────┐
              │  Phase 0: PROFILING     │  STL decomposition, stationarity
              │  trend, seasonality,    │  tests (ADF, KPSS), outlier
              │  outlier detection      │  detection (IQR)
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │  Phase 1: TRANSFORMS    │  Grid search over identity, log,
              │  + DIFFERENCING         │  sqrt, Box-Cox, Yeo-Johnson +
              │                         │  fractional d via ADF
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │  Phase 2: FEATURES      │  Fourier seasonal terms (auto K),
              │                         │  lag selection (PACF + MI),
              │                         │  exogenous variables
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │  Phase 3: CV SETUP      │  Expanding + sliding windows
              │                         │  with temporal ordering
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │  Phases 4–6: TRAINING   │◄──────────────────────┐
              │  + DIAGNOSTIC LOOP      │                       │
              │                         │  ┌──────────────────┐ │
              │  For each CV fold:      │  │ 7 statistical    │ │
              │    fit model             │  │ tests on         │ │
              │    predict               │  │ residuals        │ │
              │    diagnose residuals ───┼─►│                  │ │
              │    apply correction  ◄───┼──│ priority action  │ │
              │    accumulate ───────────┼──┘                  │ │
              │    re-diagnose ──────────┼─────────────────────┘ │
              │                         │  Loop until white noise
              └────────────┬────────────┘  or convergence
                           │
              ┌────────────▼────────────┐
              │  Phase 7: ENSEMBLE      │  Correlation analysis,
              │                         │  inverse-RMSE weights,
              │                         │  Model Confidence Set
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │  Phase 8: UNCERTAINTY   │  Conformal prediction intervals
              │                         │  (distribution-free coverage)
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │  Phase 9: BAYESIAN      │  Optional BSTS layer
              │  (optional)             │  with structural decomposition
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │  Phase 10: FORECAST     │  Final point forecast +
              │  + REPORT               │  prediction intervals +
              │                         │  architecture report
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │    DiagBoostResult      │
              │  forecast, intervals,   │
              │  diagnostics, report    │
              └─────────────────────────┘
```

---

## The Diagnostic Loop (Phases 4–6)

This is the core innovation. At each iteration, seven statistical tests run on the residuals:

| Test | Detects | Correction |
|------|---------|------------|
| **Ljung-Box** | Autocorrelation in residuals | AR correction (ARIMA on residuals) |
| **ACF lag-1** | Immediate serial dependence | AR correction |
| **ADF** | Non-stationarity of residuals | Differencing adjustment |
| **Breusch-Pagan** | Heteroscedasticity (non-constant variance) | Transformation correction |
| **ARCH** | Volatility clustering | GARCH(1,1) correction |
| **Exog correlation** | Unexplained exogenous signal | Feature addition |
| **Shapiro-Wilk** | Non-normality of residuals | Uncertainty method switch |

The algorithm applies corrections in priority order (autocorrelation first, since it's the most common and impactful), accumulates them like boosting, and stops when all tests pass or no further improvement is achievable.

---

## Installation

```bash
# Clone and install
git clone https://github.com/danielregalado/diagboost-ts.git
cd diagboost-ts
pip install -e .

# With Prophet support
pip install -e ".[prophet]"

# With all optional models
pip install -e ".[full]"
```

### Dependencies

**Required:** numpy, pandas, scipy, statsmodels, scikit-learn, matplotlib, seaborn

**Optional:** prophet (Facebook Prophet model), pymc (Bayesian BSTS), arch (GARCH models)

---

## Usage

### Minimal (3 lines)

```python
from diagboost_ts import DiagBoostTS

engine = DiagBoostTS(y, freq='M', config='quick')
result = engine.fit(horizon=12)
```

### Full Configuration

```python
from diagboost_ts import DiagBoostTS, DiagBoostConfig

config = DiagBoostConfig(
    horizon=12,
    freq='M',
    max_iterations=8,
    transformations=['none', 'log', 'sqrt', 'boxcox', 'yeojohnson'],
    fourier_k_range=[1, 2, 3],
    models=['sarimax', 'prophet'],
    cv_n_folds=5,
    cv_strategy='both',              # expanding + sliding windows
    confidence_levels=[0.80, 0.95],
    verbose=1,
)

engine = DiagBoostTS(y, freq='M', config=config)
result = engine.fit()
```

### Working with Results

```python
# Summary statistics
result.summary()

# Full architecture report (every decision explained)
result.print_report()

# Diagnostic iteration grid
result.display_diagnostics()

# Access forecasts directly
result.forecast          # point forecast (np.ndarray)
result.lower_95          # lower 95% prediction interval
result.upper_95          # upper 95% prediction interval
result.cv_mase           # cross-validated MASE score

# Plot forecast with confidence intervals
result.plot_forecast()
```

### Series Profiling (standalone)

```python
from diagboost_ts.preprocessing.profiling import profile_series
import pandas as pd

profile = profile_series(pd.Series(y), freq='M', seasonal_period=12)
print(f"Trend strength:    {profile.trend_strength:.3f}")
print(f"Seasonal strength: {profile.seasonal_strength:.3f}")
print(f"Stationarity:      {profile.stationarity_interpretation}")
```

---

## Configuration Reference

Key parameters in `DiagBoostConfig`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `horizon` | `12` | Forecast horizon (number of steps ahead) |
| `freq` | `'M'` | Time series frequency (`'D'`, `'W'`, `'M'`, `'Q'`, `'Y'`) |
| `max_iterations` | `10` | Maximum diagnostic-correction iterations per fold |
| `models` | `['sarimax']` | Models to train (`'sarimax'`, `'prophet'`, `'bsts'`) |
| `transformations` | `['none', 'log', 'sqrt']` | Transformation candidates |
| `cv_n_folds` | `5` | Number of cross-validation folds |
| `cv_strategy` | `'both'` | CV strategy: `'expanding'`, `'sliding'`, or `'both'` |
| `confidence_levels` | `[0.80, 0.95]` | Prediction interval coverage levels |
| `fourier_k_range` | `[1, 2, 3]` | Fourier harmonics to evaluate |
| `improvement_threshold` | `0.01` | Minimum RMSE improvement to continue iterating |
| `verbose` | `1` | Logging level (0=silent, 1=phases, 2=details, 3=debug) |

For a complete reference, see [`docs/api_reference.md`](docs/api_reference.md).

---

## Key Metrics

DiagBoostTS uses **MASE** (Mean Absolute Scaled Error) as its primary evaluation metric:

```
MASE = MAE(model) / MAE(naive_seasonal)
```

- **MASE < 1.0** — model beats the naive seasonal baseline
- **MASE < 0.5** — exceptional forecast quality
- **MASE = 1.0** — equivalent to repeating last year's values

The naive seasonal baseline is the strongest simple benchmark for seasonal time series, making MASE a rigorous and interpretable metric.

---

## Why DiagBoostTS?

| Approach | Limitation | DiagBoostTS |
|----------|-----------|-------------|
| Single ARIMA / ETS | Fixed model structure, manual tuning | Adaptive structure built from diagnostics |
| Auto-ARIMA | Only searches ARIMA family | Searches across transformations, features, corrections |
| Prophet | Good defaults but no residual analysis | Diagnoses residual pathologies and fixes them |
| Ensemble methods | Average models without understanding why | Ensemble only when models are decorrelated (MCS) |
| Deep learning | Black box, needs large data | Full audit trail, works on short series (n > 36) |

---

## Project Structure

```
diagboost-ts/
├── diagboost_ts/              # Source code
│   ├── core/                  # Engine + configuration
│   ├── preprocessing/         # Profiling, transforms, differencing
│   ├── features/              # Fourier terms, lag selection
│   ├── models/                # SARIMAX, Prophet, BSTS wrappers
│   ├── diagnostics/           # Statistical tests + corrections
│   ├── cv/                    # Cross-validation
│   ├── ensemble/              # Weighting + Model Confidence Set
│   ├── uncertainty/           # Conformal prediction
│   ├── reporting/             # Visualizations + reports
│   └── utils/                 # Metrics + validators
├── docs/                      # Theory + architecture docs
├── examples/                  # Jupyter notebooks
└── tests/                     # Test suite
```

Each module has its own `README.md` with detailed documentation. See the [`docs/`](docs/) folder for the mathematical framework and architectural deep dives.

---

## Documentation

- **[Theory & Mathematical Framework](docs/theory.md)** — The math behind every component
- **[Architecture Deep Dive](docs/architecture.md)** — Phase-by-phase pipeline walkthrough
- **[Diagnostic Tests & Corrections](docs/diagnostics.md)** — The 7 tests and how corrections work
- **[API Reference](docs/api_reference.md)** — Classes, methods, and parameters

---

## Examples

| Notebook | Description |
|----------|-------------|
| [`01_quick_start.ipynb`](examples/01_quick_start.ipynb) | Minimal 3-line usage |
| [`02_full_pipeline.ipynb`](examples/02_full_pipeline.ipynb) | Complete walkthrough with visualizations |
| [`03_custom_config.ipynb`](examples/03_custom_config.ipynb) | Advanced configuration and tuning |

---

## Theoretical Foundations

DiagBoostTS draws on established statistical methods:

- **Iterative Residual Correction** — Inspired by gradient boosting (Friedman 2001), applied to time series residual diagnostics
- **Fractional Differencing** — Hosking (1981), preserving long memory while achieving stationarity
- **Conformal Prediction** — Vovk, Gammerman & Shafer (2005), distribution-free prediction intervals
- **Conformalized Quantile Regression** — Romano, Patterson & Candes (2019), asymmetric calibrated intervals
- **Model Confidence Set** — Hansen, Lunde & Nason (2011), statistically rigorous model selection
- **STL Decomposition** — Cleveland et al. (1990), robust seasonal-trend decomposition

For the full mathematical framework, see [`docs/theory.md`](docs/theory.md).

---

## Citation

If you use DiagBoostTS in your research, please cite:

```bibtex
@software{regalado2026diagboostts,
  author  = {Regalado, Daniel},
  title   = {DiagBoostTS: Iterative Diagnostic Boosting for Time Series Forecasting},
  year    = {2026},
  url     = {https://github.com/danielregalado/diagboost-ts},
  version = {1.0.0}
}
```

---

## Contributing

Contributions are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for guidelines.

---

## License

MIT License. See [`LICENSE`](LICENSE) for details.

---

<div align="center">

**Built by [Daniel Regalado](mailto:dxr1491@miami.edu) · University of Miami**

</div>
