# Changelog

All notable changes to DiagBoostTS will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-02-26

### Added
- Complete 10-phase iterative diagnostic boosting pipeline
- Series profiling with STL decomposition, stationarity testing, and outlier detection
- Transformation grid search (identity, log, sqrt, Box-Cox, Yeo-Johnson) with CV-based selection
- Fractional differencing for memory-preserving stationarity
- Fourier seasonal feature engineering with automatic K selection
- Lag selection via PACF, Mutual Information, and Granger Causality
- Residual-driven feature discovery
- SARIMAX wrapper with automatic order selection
- Prophet wrapper with Fourier regressor support
- Bayesian Structural Time Series (BSTS) wrapper with PyMC/NumPyro backends
- Diagnostic battery: Ljung-Box, Shapiro-Wilk, ADF, Breusch-Pagan, ARCH, ACF lag-1, exogenous correlation
- Priority-ordered decision matrix mapping test failures to corrective actions
- AR correction, Fourier correction, GARCH correction, feature addition correction
- Expanding and sliding window cross-validation
- RMSE, MAE, MASE, MAPE, and SMAPE metrics
- Inverse-RMSE ensemble weighting with correlation-based ensembling decisions
- Model Confidence Set (Hansen 2011) for statistically rigorous model selection
- Conformal prediction intervals (distribution-free)
- Conformalized Quantile Regression (CQR) for asymmetric intervals
- Bloomberg terminal-inspired dark theme for all visualizations
- Architecture report with full decision audit trail
- Residual grid tracking every iteration with pass/fail status for all 7 tests
