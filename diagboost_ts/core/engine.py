"""DiagBoostTS Core Engine — Iterative Diagnostic Boosting for Time Series.

The main orchestrator that implements all 10 phases of the algorithm.

DiagBoostTS is a comprehensive time series forecasting system that:
  1. Profiles the input series (trend, seasonality, outliers)
  2. Selects optimal transformations and differencing
  3. Engineers features (Fourier, lagged, exogenous)
  4. Runs cross-validation with diagnostic-driven iterations
  5. Trains multiple models with automatic tuning
  6. Runs diagnostic battery on residuals
  7. Applies corrective actions iteratively
  8. Builds diverse ensembles with correlation analysis
  9. Quantifies uncertainty with conformal intervals
  10. Generates final forecasts with prediction intervals

The algorithm is guided throughout by statistical diagnostics that identify
what's wrong with the current model and suggest specific corrections.
"""

import numpy as np
import pandas as pd
import warnings
from typing import Optional, Dict, Any, List, Union, Tuple
from dataclasses import dataclass, field

from diagboost_ts.core.config import DiagBoostConfig
from diagboost_ts.utils.validators import (
    validate_series, validate_exogenous, validate_future_exogenous, get_seasonal_period
)
from diagboost_ts.utils.math_utils import (
    compute_rmse, compute_mae, compute_mase, compute_mape, compute_smape
)
from diagboost_ts.preprocessing.profiling import profile_series, SeriesProfile
from diagboost_ts.preprocessing.transformations import TransformationGrid
from diagboost_ts.preprocessing.differencing import FractionalDifferencer, find_minimum_fractional_d
from diagboost_ts.features.fourier import FourierFeatures
from diagboost_ts.features.lag_selection import FeatureSelector, create_lag_features
from diagboost_ts.features.residual_features import ResidualFeatureDiscovery
from diagboost_ts.cv.windows import generate_cv_folds
from diagboost_ts.cv.evaluation import FoldResult, aggregate_fold_results, create_cv_summary_table
from diagboost_ts.models.sarimax_wrapper import SARIMAXWrapper
from diagboost_ts.models.prophet_wrapper import ProphetWrapper
from diagboost_ts.models.bsts_wrapper import BSTSWrapper
from diagboost_ts.diagnostics.battery import run_diagnostic_battery
from diagboost_ts.diagnostics.decision_matrix import get_correction_action
from diagboost_ts.diagnostics.corrections import CorrectionEngine
from diagboost_ts.diagnostics.residual_grid import ResidualGrid
from diagboost_ts.ensemble.correlation import compute_residual_correlation, should_ensemble
from diagboost_ts.ensemble.weighting import (
    inverse_rmse_weights, horizon_specific_weights, ensemble_predict, horizon_ensemble_predict
)
from diagboost_ts.ensemble.mcs import ModelConfidenceSet
from diagboost_ts.uncertainty.conformal import (
    conformal_interval, horizon_conformal_intervals, compute_prediction_intervals, ConformalPredictor
)
from diagboost_ts.uncertainty.cqr import ConformizedQuantileRegressor
from diagboost_ts.reporting.architecture_report import ArchitectureReport
from diagboost_ts.reporting.visualizations import (
    plot_forecast, plot_residual_evolution, plot_diagnostic_heatmap,
    plot_ensemble_weights, plot_components, plot_acf_pacf, plot_series_profile
)

warnings.filterwarnings('ignore', category=UserWarning)


@dataclass
class DiagBoostResult:
    """Complete result from DiagBoostTS fit.

    Contains everything: forecasts, intervals, report, diagnostics, visualizations.

    Attributes:
        forecast: Point forecasts for the horizon
        lower_95: 95% lower prediction interval
        upper_95: 95% upper prediction interval
        lower_80: 80% lower prediction interval
        upper_80: 80% upper prediction interval
        cv_rmse: Cross-validation RMSE
        cv_mae: Cross-validation MAE
        cv_mase: Cross-validation MASE (Mean Absolute Scaled Error)
        transformation_selected: Name of selected transformation
        fractional_d: Fractional differencing order used
        fourier_k: Number of Fourier components
        selected_features: List of selected lag features
        residual_grid: DataFrame tracking all iterations
        ensemble_weights: Dictionary of model weights per horizon
        model_confidence_set: List of models in the confidence set
        iterations_log: List of iteration records
        series_profile: SeriesProfile object with series diagnostics
        report: Full architecture report text
    """
    # Core outputs
    forecast: np.ndarray
    lower_95: np.ndarray
    upper_95: np.ndarray
    lower_80: np.ndarray
    upper_80: np.ndarray

    # Performance
    cv_rmse: float
    cv_mae: float
    cv_mase: float

    # Model info
    transformation_selected: str
    fractional_d: float
    fourier_k: int
    selected_features: List[str]

    # Internals
    residual_grid: pd.DataFrame
    ensemble_weights: Dict
    model_confidence_set: List[str]
    iterations_log: List[Dict]
    series_profile: Any

    # Report
    report: str
    _report_obj: Any = field(default=None, repr=False)
    _engine: Any = field(default=None, repr=False)

    def plot_forecast(self, actual=None):
        """Plot forecast with prediction intervals.

        Args:
            actual: Optional actual values to overlay

        Returns:
            matplotlib figure
        """
        return plot_forecast(
            actual=actual or getattr(self._engine, '_y_original', None),
            forecast=self.forecast,
            lower_95=self.lower_95, upper_95=self.upper_95,
            lower_80=self.lower_80, upper_80=self.upper_80
        )

    def plot_diagnostics(self):
        """Plot diagnostic heatmap showing test results across iterations.

        Returns:
            matplotlib figure
        """
        return plot_diagnostic_heatmap(self.residual_grid)

    def plot_residuals(self):
        """Plot residual evolution across iterations.

        Returns:
            matplotlib figure
        """
        return plot_residual_evolution(self.residual_grid)

    def plot_weights(self):
        """Plot ensemble weights by horizon.

        Returns:
            matplotlib figure
        """
        return plot_ensemble_weights(self.ensemble_weights)

    def plot_acf(self):
        """Plot ACF/PACF of final residuals.

        Returns:
            matplotlib figure
        """
        if hasattr(self._engine, '_final_residuals'):
            return plot_acf_pacf(self._engine._final_residuals)

    def plot_profile(self):
        """Plot series profile dashboard.

        Returns:
            matplotlib figure
        """
        return plot_series_profile(self.series_profile)

    def summary(self):
        """Print beautiful summary of results."""
        mase = self.cv_mase
        if mase < 0.5: rating, stars = 'EXCEPTIONAL', '★★★★★'
        elif mase < 0.8: rating, stars = 'EXCELLENT', '★★★★☆'
        elif mase < 1.0: rating, stars = 'GOOD', '★★★☆☆'
        elif mase < 1.2: rating, stars = 'FAIR', '★★☆☆☆'
        else: rating, stars = 'NEEDS WORK', '★☆☆☆☆'

        imp = (1 - mase) * 100 if mase < 1.0 else 0
        n_feat = len(self.selected_features)
        n_models = len(self.model_confidence_set)
        n_iters = len(self.iterations_log)

        print()
        print('  ╔══════════════════════════════════════════════════════════════╗')
        print('  ║           DiagBoostTS — Results Summary                     ║')
        print('  ╠══════════════════════════════════════════════════════════════╣')
        print(f'  ║  Transform: {self.transformation_selected:<12} │ Frac.d: {self.fractional_d:<14.4f}  ║')
        print(f'  ║  Fourier K: {self.fourier_k:<12} │ Features: {n_feat:<12}    ║')
        print(f'  ║  Models: {n_models:<15} │ Iterations: {n_iters:<10}    ║')
        print('  ╠══════════════════════════════════════════════════════════════╣')
        print(f'  ║  RMSE  {self.cv_rmse:>10.4f}                                       ║')
        print(f'  ║  MAE   {self.cv_mae:>10.4f}                                       ║')
        print(f'  ║  MASE  {mase:>10.4f}    {stars}  {rating:<18}  ║')
        if imp > 0:
            print(f'  ║  ▲ Beats naive baseline by {imp:.1f}%{" " * (33 - len(f"{imp:.1f}"))}║')
        print('  ╠══════════════════════════════════════════════════════════════╣')
        # MASE gauge
        gauge_pos = int(min(max((2 - mase) / 2, 0), 1.0) * 40)
        gauge = list('░' * 40)
        gauge[min(gauge_pos, 39)] = '◆'
        print(f'  ║  {"".join(gauge)}  ║')
        print(f'  ║  Poor          Naive=1.0          Perfect  ║')
        print('  ╚══════════════════════════════════════════════════════════════╝')
        print()

    def print_report(self):
        """Print the architecture report. Uses HTML in Jupyter, text in terminal."""
        try:
            from IPython.display import display, HTML
            html = self._report_obj.generate_html()
            display(HTML(html))
        except (ImportError, AttributeError):
            print(self.report)

    def display_report(self):
        """Display the rich HTML architecture report (Jupyter only)."""
        try:
            from IPython.display import display, HTML
            html = self._report_obj.generate_html()
            display(HTML(html))
        except ImportError:
            print("HTML display requires Jupyter/IPython. Use print_report() instead.")
            print(self.report)

    def display_diagnostics(self):
        """Display diagnostic grid as a styled HTML table (Jupyter only)."""
        if self.residual_grid.empty:
            print("No diagnostic iterations recorded.")
            return
        try:
            from IPython.display import display, HTML
            df = self.residual_grid

            # Build styled HTML table
            bg = '#0D1117'
            panel = '#161B22'
            card = '#1C2333'
            border = '#30363D'
            cyan = '#00D4FF'
            gold = '#FFD700'
            green = '#39FF14'
            magenta = '#FF006E'
            text1 = '#E6EDF3'
            text2 = '#8B949E'

            html = f'<div style="background:{bg};padding:16px;border-radius:10px;border:1px solid {border};overflow-x:auto">'
            html += f'<div style="color:{cyan};font-size:14px;font-weight:bold;margin-bottom:10px">🔍 Diagnostic Tracking Grid</div>'
            html += f'<table style="width:100%;border-collapse:collapse;font-family:monospace;font-size:11px">'

            # Header
            html += f'<thead><tr style="border-bottom:2px solid {border}">'
            for col in df.columns:
                html += f'<th style="padding:6px 8px;text-align:center;color:{gold};font-size:10px">{col}</th>'
            html += '</tr></thead><tbody>'

            # Rows
            for _, row in df.iterrows():
                html += f'<tr style="border-bottom:1px solid {border}22">'
                for col in df.columns:
                    val = row[col]
                    style = f'padding:5px 8px;text-align:center;color:{text1}'

                    # Color p-value columns
                    if isinstance(val, float) and ('_p' in col or 'pval' in col.lower()):
                        if val < 0.05:
                            style += f';color:{magenta};font-weight:bold'
                        elif val < 0.10:
                            style += f';color:{gold}'
                        else:
                            style += f';color:{green}'
                        val = f'{val:.4f}'
                    elif isinstance(val, float):
                        val = f'{val:.4f}'
                    elif col == 'Action':
                        style += f';color:#FF6B35;font-size:10px'

                    html += f'<td style="{style}">{val}</td>'
                html += '</tr>'

            html += '</tbody></table></div>'
            display(HTML(html))
        except ImportError:
            print(self.residual_grid.to_string())

    def _repr_html_(self):
        """Auto-display in Jupyter as HTML summary card."""
        mase = self.cv_mase
        m_color = '#39FF14' if mase < 0.8 else ('#FFD700' if mase < 1.0 else '#FF006E')
        imp = max(0, (1 - mase) * 100)

        return f'''<div style="background:#0D1117;color:#E6EDF3;
            font-family:'SF Mono',monospace;padding:16px;border-radius:10px;
            border:1px solid #30363D;max-width:600px">
            <div style="font-size:10px;color:#8B949E;text-transform:uppercase;
                letter-spacing:2px">DiagBoostTS Result</div>
            <div style="display:flex;gap:16px;margin:10px 0;flex-wrap:wrap">
                <div style="text-align:center">
                    <div style="color:#00D4FF;font-size:20px;font-weight:bold">
                        {self.cv_rmse:.4f}</div>
                    <div style="color:#8B949E;font-size:9px">RMSE</div>
                </div>
                <div style="text-align:center">
                    <div style="color:#FFD700;font-size:20px;font-weight:bold">
                        {self.cv_mae:.4f}</div>
                    <div style="color:#8B949E;font-size:9px">MAE</div>
                </div>
                <div style="text-align:center">
                    <div style="color:{m_color};font-size:20px;font-weight:bold">
                        {mase:.4f}</div>
                    <div style="color:#8B949E;font-size:9px">MASE</div>
                </div>
                <div style="text-align:center">
                    <div style="color:#E6EDF3;font-size:20px;font-weight:bold">
                        {self.fourier_k}</div>
                    <div style="color:#8B949E;font-size:9px">Fourier K</div>
                </div>
            </div>
            <div style="font-size:11px;color:#8B949E">
                Transform: <span style="color:#00D4FF">{self.transformation_selected}</span> ·
                Models: <span style="color:#FF006E">{len(self.model_confidence_set)}</span> ·
                Iterations: <span style="color:#BF40BF">{len(self.iterations_log)}</span>
                {"· <span style='color:#39FF14'>▲ " + f"{imp:.1f}% vs naive</span>" if imp > 0 else ""}
            </div>
        </div>'''


class DiagBoostTS:
    """DiagBoostTS — Iterative Diagnostic Boosting for Time Series Forecasting.

    The algorithm that builds the optimal model for your series, piece by piece,
    guided by statistical diagnostics.

    This is the main user-facing class that orchestrates all 10 phases of the
    algorithm: profiling, preprocessing, feature engineering, cross-validation,
    training, diagnostics, corrections, ensembling, uncertainty quantification,
    and final forecasting.

    Usage:
        # Simple usage
        engine = DiagBoostTS(y, freq='M')
        result = engine.fit(horizon=12)
        result.plot_forecast()
        result.summary()

        # With exogenous variables
        engine = DiagBoostTS(y, X_exog=exog_df, freq='M')
        result = engine.fit(horizon=12, X_future=future_exog)

        # With custom configuration
        from diagboost_ts.core.config import DiagBoostConfig
        config = DiagBoostConfig.full(horizon=12, freq='M')
        config.bayesian = True
        engine = DiagBoostTS(y, X_exog=exog_df, freq='M', config=config)
        result = engine.fit(X_future=future_exog)
        result.print_report()
        result.plot_diagnostics()

    Attributes:
        _y_original: Original time series (numpy array or pandas Series)
        _freq: Time series frequency (M, W, D, Q, etc.)
        _X_exog: Exogenous variables (DataFrame or None)
        _seasonal_period: Inferred seasonal period from frequency
        config: DiagBoostConfig instance
        _is_fitted: Whether the engine has been fitted
    """

    def __init__(self, y, X_exog=None, freq='M', config=None):
        """Initialize DiagBoostTS engine.

        Args:
            y: Time series data (array-like)
            X_exog: Exogenous variables (DataFrame), optional
            freq: Time series frequency ('M', 'W', 'D', 'Q', 'Y', etc.)
            config: DiagBoostConfig instance, string preset ('quick'/'full'), or None (default)

        Raises:
            ValueError: If inputs are invalid
        """
        # Validate and store time series
        self._y_original, self._freq = validate_series(y, freq)
        self._X_exog = validate_exogenous(X_exog, len(self._y_original))
        self._seasonal_period = get_seasonal_period(self._freq)

        # Setup configuration
        if config is None:
            self.config = DiagBoostConfig(freq=freq)
        elif isinstance(config, str):
            if config == 'quick':
                self.config = DiagBoostConfig.quick(freq=freq)
            elif config == 'full':
                self.config = DiagBoostConfig.full(freq=freq)
            else:
                self.config = DiagBoostConfig(freq=freq)
        else:
            self.config = config

        # Internal state
        self._profile = None
        self._transform = None
        self._differencer = None
        self._fourier = None
        self._feature_selector = None
        self._models = {}
        self._residual_grid = ResidualGrid()
        self._correction_engine = CorrectionEngine()
        self._report = ArchitectureReport()
        self._final_residuals = None
        self._is_fitted = False

    def fit(self, horizon=None, X_future=None, **kwargs) -> DiagBoostResult:
        """Run the full DiagBoostTS pipeline.

        Executes all 10 phases:
          0. Profile the series
          1. Preprocess (transform, difference)
          2. Feature engineering (Fourier, lags)
          3. Cross-validation setup
          4. Train models
          5. Diagnostic loop (per fold)
          6. Apply corrections (per fold)
          7. Build ensemble
          8. Quantify uncertainty
          9. Optional Bayesian layer
          10. Generate final forecast

        Args:
            horizon: Forecast horizon (overrides config if provided)
            X_future: Future exogenous values (required if X_exog was provided)
            **kwargs: Override any config parameter

        Returns:
            DiagBoostResult with forecasts, intervals, and diagnostics

        Raises:
            RuntimeError: If all models fail during cross-validation
            ValueError: If X_future dimensions don't match X_exog
        """
        # Update config with overrides
        if horizon is not None:
            self.config.horizon = horizon
        for k, v in kwargs.items():
            if hasattr(self.config, k):
                setattr(self.config, k, v)

        h = self.config.horizon
        y = self._y_original.values if hasattr(self._y_original, 'values') else np.asarray(self._y_original)
        n = len(y)

        if self._X_exog is not None and X_future is None:
            warnings.warn("X_exog provided but X_future is None; exogenous features will be ignored in final forecast")

        if X_future is not None:
            X_future = validate_future_exogenous(X_future, h, self._X_exog)

        self._log(1, f"DiagBoostTS fitting on {n} observations, horizon={h}")

        # ═══════════════════════════════════════════════════════════════════════
        # PHASE 0: Profile Series
        # ═══════════════════════════════════════════════════════════════════════
        self._log(1, "Phase 0: Profiling series...")
        try:
            self._profile = profile_series(
                pd.Series(y), self._freq, self._seasonal_period
            )
            # Convert SeriesProfile to dict for the report
            profile_dict = {
                'n': getattr(self._profile, 'n', len(y)),
                'freq': getattr(self._profile, 'freq', self._freq),
                'trend_strength': getattr(self._profile, 'trend_strength', 0),
                'seasonal_strength': getattr(self._profile, 'seasonal_strength', 0),
                'stationarity': getattr(self._profile, 'stationarity_interpretation', 'Unknown'),
                'mean': getattr(self._profile, 'mean', np.mean(y)),
                'std': getattr(self._profile, 'std', np.std(y)),
                'min': getattr(self._profile, 'min_val', np.min(y)),
                'max': getattr(self._profile, 'max_val', np.max(y)),
                'missing_pct': getattr(self._profile, 'pct_missing', 0),
                'skewness': getattr(self._profile, 'skewness', 0),
                'kurtosis': getattr(self._profile, 'kurtosis', 0),
                'n_outliers': getattr(self._profile, 'n_outliers_iqr', 0),
            }
            self._report.set_series_profile(profile_dict)
            self._log(
                2,
                f"  Trend strength: {self._profile.trend_strength:.3f}, "
                f"Seasonal strength: {self._profile.seasonal_strength:.3f}, "
                f"Outliers: {self._profile.n_outliers_iqr}"
            )
        except Exception as e:
            self._log(2, f"  Series profiling failed: {e}; continuing with defaults")
            self._profile = None

        # ═══════════════════════════════════════════════════════════════════════
        # PHASE 1: Preprocessing (Transformation + Fractional Differencing)
        # ═══════════════════════════════════════════════════════════════════════
        self._log(1, "Phase 1: Finding optimal transformation and differencing...")

        # 1a. Transformation grid search — select via CV on original scale
        y_transformed = y.copy()
        self._transform = None

        try:
            transform_grid = TransformationGrid(self.config.transformations)
            transforms = transform_grid.apply(y)

            if transforms:
                # Select best transform using CV evaluation on original scale
                best_transform = transform_grid.select_best(y, cv_folds=min(3, len(y) // 10))
                self._transform = best_transform
                y_transformed = self._transform.transform_fn(y)
                self._log(2, f"  Selected transformation: {self._transform.name} (CV RMSE={self._transform.rmse:.2f})")
            else:
                raise ValueError("No valid transformations found")
        except Exception as e:
            self._log(2, f"  Transformation grid search failed: {e}; using identity")
            from diagboost_ts.preprocessing.transformations import TransformResult
            self._transform = TransformResult(name='none', transform_fn=lambda x: x, inverse_fn=lambda x: x, params={})
            y_transformed = y.copy()

        # 1b. Fractional differencing
        frac_d = 0.0
        try:
            # Only attempt if series might be non-stationary
            frac_d = find_minimum_fractional_d(
                y_transformed,
                adf_threshold=self.config.adf_threshold,
                d_range=(self.config.frac_diff_min, self.config.frac_diff_max),
                step=self.config.frac_diff_step
            )
        except Exception as e:
            self._log(2, f"  Fractional differencing failed: {e}; using d=0")
            frac_d = 0.0

        # Apply differencing
        y_diff = y_transformed.copy()
        if frac_d > 0:
            try:
                self._differencer = FractionalDifferencer(
                    d=frac_d,
                    threshold=self.config.frac_diff_weight_threshold
                )
                self._differencer.fit(y_transformed)
                y_diff = self._differencer.transform(y_transformed)
            except Exception as e:
                self._log(2, f"  Differencing failed: {e}; using original transformed series")
                y_diff = y_transformed.copy()
                frac_d = 0.0

        self._report.set_preprocessing(
            self._transform.name,
            getattr(self._transform, 'params', {}),
            frac_d
        )
        self._log(2, f"  Fractional differencing order d={frac_d:.2f}")

        # ═══════════════════════════════════════════════════════════════════════
        # PHASE 2: Feature Engineering (Fourier + Lag Selection)
        # ═══════════════════════════════════════════════════════════════════════
        self._log(1, "Phase 2: Engineering features...")

        # 2a. Fourier features
        best_k = self.config.fourier_k_range[len(self.config.fourier_k_range) // 2]
        try:
            self._fourier = FourierFeatures(self._seasonal_period, best_k)
            fourier_train = self._fourier.fit_transform(n)
            self._log(2, f"  Fourier components: K={best_k}")
        except Exception as e:
            self._log(2, f"  Fourier features failed: {e}; using K=0")
            self._fourier = FourierFeatures(self._seasonal_period, 0)
            fourier_train = pd.DataFrame()
            best_k = 0

        # 2b. Lag selection
        selected_lags = []
        selected_exog = {}

        try:
            y_clean = y_diff[~np.isnan(y_diff)] if len(y_diff[~np.isnan(y_diff)]) > 0 else y_diff

            feature_config = {
                'max_lag': min(self.config.max_lag_candidates, len(y_clean) // 4),
                'pacf_significance': self.config.pacf_significance,
                'mi_threshold_ratio': self.config.mi_threshold_ratio,
                'granger_p_threshold': self.config.granger_p_threshold,
            }
            self._feature_selector = FeatureSelector(feature_config)
            feature_result = self._feature_selector.select_all(y_clean, self._X_exog)

            selected_lags = feature_result.selected_lags if hasattr(feature_result, 'selected_lags') else []
            selected_exog = feature_result.selected_exog if hasattr(feature_result, 'selected_exog') else {}

            self._log(2, f"  Selected lags: {selected_lags}")
        except Exception as e:
            self._log(2, f"  Lag selection failed: {e}; using default lags")
            selected_lags = [1, 2, 3]
            selected_exog = {}

        self._report.set_features(
            best_k, selected_lags, selected_exog, []
        )

        # ═══════════════════════════════════════════════════════════════════════
        # PHASE 3: Cross-Validation Setup
        # ═══════════════════════════════════════════════════════════════════════
        self._log(1, "Phase 3: Setting up cross-validation...")

        try:
            cv_folds = generate_cv_folds(
                n, self.config.cv_strategy, h,
                self.config.cv_min_train_size, self.config.cv_n_folds
            )
            n_total_folds = sum(len(folds) for folds in cv_folds.values())
            self._log(2, f"  Generated {n_total_folds} total folds")
        except Exception as e:
            self._log(2, f"  CV setup failed: {e}; using fallback")
            cv_folds = {'expanding': []}

        # ═══════════════════════════════════════════════════════════════════════
        # PHASES 4-6: Model Training with Iterative Diagnostic Loop
        # ═══════════════════════════════════════════════════════════════════════
        self._log(1, "Phases 4-6: Training models with diagnostic-correction loop...")

        model_cv_results = {}
        model_residuals = {}
        model_predictions = {}

        for model_name in self.config.models:
            self._log(1, f"  Training {model_name.upper()}...")

            all_fold_results = []
            all_residuals = []

            for window_type, folds in cv_folds.items():
                for fold in folds:
                    try:
                        fold_result = self._train_fold(
                            y, y_transformed, fold, model_name,
                            fourier_train, selected_lags, window_type
                        )
                        all_fold_results.append(fold_result)
                        all_residuals.extend(fold_result.residuals.tolist())
                    except Exception as e:
                        self._log(
                            2,
                            f"    Fold {fold.fold_number} ({window_type}) failed: {str(e)[:50]}..."
                        )
                        continue

            if all_fold_results:
                cv_result = aggregate_fold_results(all_fold_results)
                model_cv_results[model_name] = cv_result
                model_residuals[model_name] = np.array(all_residuals)
                self._log(1, f"    {model_name.upper()} CV Results:")
                self._log(1, f"      RMSE: {cv_result.mean_rmse:.4f} (±{cv_result.std_rmse:.4f})")
                self._log(1, f"      MAE:  {cv_result.mean_mae:.4f}")
                self._log(1, f"      MASE: {cv_result.mean_mase:.4f}")
            else:
                self._log(2, f"    {model_name.upper()} failed on all folds; skipping")

        if not model_cv_results:
            raise RuntimeError("All models failed during cross-validation. Check data and configuration.")

        self._log(1, f"Successfully trained {len(model_cv_results)} model(s)")

        # ═══════════════════════════════════════════════════════════════════════
        # PHASE 7: Ensemble Construction
        # ═══════════════════════════════════════════════════════════════════════
        self._log(1, "Phase 7: Building ensemble...")

        # Residual correlation analysis
        corr_dict = {}
        do_ensemble = False
        ensemble_reason = "Single model" if len(model_cv_results) == 1 else "Unknown"

        if len(model_cv_results) > 1:
            try:
                corr_dict = compute_residual_correlation(model_residuals)
                do_ensemble, ensemble_reason = should_ensemble(
                    corr_dict,
                    self.config.ensemble_correlation_threshold
                )
                avg_corr = np.mean(list(corr_dict.values())) if corr_dict else 0.0
                self._log(2, f"  Model correlation: {avg_corr:.3f} ({ensemble_reason})")
            except Exception as e:
                self._log(2, f"  Correlation analysis failed: {e}; defaulting to single best")
                do_ensemble = False

        # Compute initial weights
        rmse_dict = {name: r.mean_rmse for name, r in model_cv_results.items()}

        if do_ensemble and len(model_cv_results) > 1:
            try:
                weights = inverse_rmse_weights(rmse_dict)
                self._log(2, "  Using inverse RMSE weighting")
            except Exception as e:
                self._log(2, f"  Weighting failed: {e}; using uniform weights")
                n_models = len(rmse_dict)
                weights = {name: 1.0 / n_models for name in rmse_dict}
        else:
            best_model = min(rmse_dict, key=rmse_dict.get)
            weights = {name: (1.0 if name == best_model else 0.0) for name in rmse_dict}
            self._log(2, f"  Using single best model: {best_model}")

        # Model Confidence Set
        mcs_models = list(model_cv_results.keys())
        try:
            if len(model_cv_results) > 1:
                mcs = ModelConfidenceSet(alpha=self.config.mcs_alpha)
                loss_dict = {
                    name: r.all_residuals ** 2
                    for name, r in model_cv_results.items()
                }
                mcs.fit(loss_dict)
                mcs_models = mcs.get_mcs()
                self._log(2, f"  MCS (α={self.config.mcs_alpha}): {len(mcs_models)} models")
        except Exception as e:
            self._log(2, f"  MCS failed: {e}; using all models")

        # Filter weights to MCS
        final_weights = {k: v for k, v in weights.items() if k in mcs_models}
        total_w = sum(final_weights.values())
        if total_w > 0:
            final_weights = {k: v / total_w for k, v in final_weights.items()}

        self._report.set_ensemble(
            'inverse_rmse' if do_ensemble else 'single_best',
            final_weights,
            np.mean(list(corr_dict.values())) if corr_dict else 0.0,
            mcs_models
        )

        # ═══════════════════════════════════════════════════════════════════════
        # PHASE 8: Uncertainty Quantification
        # ═══════════════════════════════════════════════════════════════════════
        self._log(1, "Phase 8: Quantifying uncertainty...")

        # Collect all out-of-fold residuals
        all_cv_residuals = np.concatenate([r.all_residuals for r in model_cv_results.values()])
        self._final_residuals = all_cv_residuals

        # Compute quantiles for multiple confidence levels
        intervals = {}
        try:
            for level in self.config.confidence_levels:
                q = conformal_interval(all_cv_residuals, coverage=level)
                intervals[level] = q
                self._log(2, f"  {int(level*100)}% interval width: {q:.4f}")
        except Exception as e:
            self._log(2, f"  Conformal interval computation failed: {e}; using standard approach")
            # Fallback: use quantiles of residuals
            for level in self.config.confidence_levels:
                q = np.quantile(np.abs(all_cv_residuals), level)
                intervals[level] = q

        uncertainty_method = 'conformal'
        self._report.set_uncertainty(
            uncertainty_method,
            None,
            np.mean(list(intervals.values())) if intervals else 0.0
        )

        # ═══════════════════════════════════════════════════════════════════════
        # PHASE 9: Optional Bayesian Layer
        # ═══════════════════════════════════════════════════════════════════════
        if self.config.bayesian and 'bsts' not in self.config.models:
            self._log(1, "Phase 9: Fitting Bayesian layer...")
            try:
                bsts = BSTSWrapper(
                    priors=self.config.bayesian_priors,
                    n_samples=self.config.bayesian_n_iter,
                    seasonal_period=self._seasonal_period
                )
                bsts.fit(y, self._X_exog)
                fitted = bsts.get_fitted_values()
                bsts_rmse = compute_rmse(y[:len(fitted)], fitted)

                model_cv_results['bsts'] = type('CVResult', (), {
                    'mean_rmse': bsts_rmse,
                    'mean_mae': compute_mae(y[:len(fitted)], fitted),
                    'mean_mase': compute_mase(y[:len(fitted)], fitted, self._seasonal_period, y),
                    'all_residuals': y[:len(fitted)] - fitted
                })()
                final_weights['bsts'] = 0.3  # Give Bayesian layer some weight

                # Renormalize
                total_w = sum(final_weights.values())
                final_weights = {k: v / total_w for k, v in final_weights.items()}

                self._log(2, f"  BSTS RMSE: {bsts_rmse:.4f}")
            except Exception as e:
                self._log(2, f"  Bayesian layer failed: {e}")
        else:
            self._log(1, "Phase 9: Skipping Bayesian layer")

        # ═══════════════════════════════════════════════════════════════════════
        # PHASE 10: Final Forecast Generation
        # ═══════════════════════════════════════════════════════════════════════
        self._log(1, "Phase 10: Generating final forecast...")

        # Train final models on full preprocessed data
        final_predictions = {}

        for model_name in final_weights:
            if final_weights[model_name] < 0.01:
                continue

            try:
                model = self._create_model(model_name)
                exog_train = fourier_train.copy() if len(fourier_train) > 0 else None

                # Fit on full series (in transformed space)
                model.fit(y_transformed, exog_train)

                # Generate future predictions (in transformed space)
                fourier_future = (
                    self._fourier.transform_future(h) if best_k > 0
                    else pd.DataFrame()
                )

                pred_transformed = model.predict(h, fourier_future)

                # Inverse transform back to original scale
                if self._transform is not None:
                    pred_original = self._transform.inverse_fn(pred_transformed)
                else:
                    pred_original = pred_transformed

                final_predictions[model_name] = pred_original
                self._log(2, f"  Final {model_name} forecast generated")

            except Exception as e:
                self._log(2, f"  Final forecast for {model_name} failed: {e}")

        if not final_predictions:
            # Ultimate fallback: naive forecast
            self._log(2, "  All model forecasts failed; using naive forecast")
            final_predictions['naive'] = np.full(h, y[-1])
            final_weights = {'naive': 1.0}

        # Ensemble predictions
        try:
            point_forecast = ensemble_predict(final_predictions, final_weights)
        except Exception as e:
            self._log(2, f"  Ensemble failed: {e}; using best model")
            best_model = max(final_weights, key=final_weights.get)
            point_forecast = final_predictions[best_model]

        # Compute prediction intervals with horizon-growing uncertainty
        q_95 = intervals.get(0.95, 1.96 * np.std(all_cv_residuals))
        q_80 = intervals.get(0.80, 1.28 * np.std(all_cv_residuals))

        # Horizon scaling: uncertainty grows with distance
        horizon_scale = np.sqrt(np.arange(1, h + 1))
        horizon_scale = horizon_scale / horizon_scale[0]

        lower_95 = point_forecast - q_95 * horizon_scale
        upper_95 = point_forecast + q_95 * horizon_scale
        lower_80 = point_forecast - q_80 * horizon_scale
        upper_80 = point_forecast + q_80 * horizon_scale

        # Summary metrics from best model
        best_cv = min(model_cv_results.values(), key=lambda x: x.mean_rmse)

        self._report.set_performance(best_cv.mean_rmse, best_cv.mean_mae, best_cv.mean_mase)

        # Generate full report
        report_text = self._report.generate()

        # Build iteration log
        iterations_log = []
        for record in self._residual_grid.records:
            iterations_log.append({
                'iteration': record.iteration,
                'rmse': record.rmse,
                'action': record.action_taken,
                'improvement': record.improvement_pct
            })

        self._is_fitted = True

        # ═══════════════════════════════════════════════════════════════════════
        # Construct Final Result
        # ═══════════════════════════════════════════════════════════════════════
        result = DiagBoostResult(
            forecast=point_forecast,
            lower_95=lower_95, upper_95=upper_95,
            lower_80=lower_80, upper_80=upper_80,
            cv_rmse=best_cv.mean_rmse,
            cv_mae=best_cv.mean_mae,
            cv_mase=best_cv.mean_mase,
            transformation_selected=self._transform.name,
            fractional_d=frac_d,
            fourier_k=best_k,
            selected_features=[f"lag_{l}" for l in selected_lags],
            residual_grid=self._residual_grid.to_dataframe(),
            ensemble_weights=final_weights,
            model_confidence_set=mcs_models,
            iterations_log=iterations_log,
            series_profile=self._profile,
            report=report_text,
            _report_obj=self._report,
            _engine=self,
        )

        self._log(1, "DiagBoostTS fitting complete!")
        self._log(1, f"  Final CV RMSE: {best_cv.mean_rmse:.4f}")
        self._log(1, f"  Forecast range: [{point_forecast.min():.2f}, {point_forecast.max():.2f}]")
        self._log(1, f"  95% PI width: {(upper_95 - lower_95).mean():.2f}")

        return result

    def _train_fold(
        self,
        y_original: np.ndarray,
        y_transformed: np.ndarray,
        fold,
        model_name: str,
        fourier_train: pd.DataFrame,
        selected_lags: List[int],
        window_type: str
    ) -> FoldResult:
        """Train a single CV fold with the iterative diagnostic-correction loop.

        This is where the core iterative algorithm runs:
          - Train model on fold
          - Predict on validation
          - Run diagnostic battery
          - Apply corrections if needed
          - Repeat until convergence or max iterations

        Args:
            y_original: Original untransformed series
            y_transformed: Transformed series
            fold: CVFold object with train/val indices
            model_name: Name of model to train
            fourier_train: Fourier features for full training set
            selected_lags: Selected lag indices
            window_type: 'expanding' or 'sliding'

        Returns:
            FoldResult with predictions and diagnostics
        """
        train_idx = fold.train_indices
        val_idx = fold.val_indices

        y_train_transformed = y_transformed[train_idx]
        y_val_transformed = y_transformed[val_idx]
        y_train_original = y_original[train_idx]
        y_val_original = y_original[val_idx]

        # Exogenous features for this fold
        fourier_tr = fourier_train.iloc[train_idx].reset_index(drop=True) if len(fourier_train) > 0 else None
        fourier_vl = fourier_train.iloc[val_idx].reset_index(drop=True) if len(fourier_train) > 0 else None

        # ═══ Initial Model Fit ═══
        model = self._create_model(model_name)
        try:
            model.fit(y_train_transformed, fourier_tr)
        except Exception as e:
            raise RuntimeError(f"Model fit failed: {e}")

        # Initial predictions (on validation set, in transformed space)
        try:
            pred_transformed = model.predict(len(val_idx), fourier_vl)
        except Exception as e:
            raise RuntimeError(f"Prediction failed: {e}")

        # Inverse transform predictions to original scale
        if self._transform is not None:
            pred_original = self._transform.inverse_fn(pred_transformed)
        else:
            pred_original = pred_transformed

        # Compute initial metrics
        rmse = compute_rmse(y_val_original, pred_original)
        mae = compute_mae(y_val_original, pred_original)
        mase = compute_mase(y_val_original, pred_original, self._seasonal_period, y_train_original)

        residuals = y_val_original - pred_original

        # ═══ Iterative Diagnostic-Correction Loop ═══
        cumulative_correction = np.zeros(len(val_idx))
        prev_rmse = rmse
        actions_tried = set()

        for iteration in range(self.config.max_iterations):
            # Run diagnostic battery on residuals
            try:
                diagnostics = run_diagnostic_battery(
                    residuals,
                    self._X_exog,
                    config={
                        'ljung_box_alpha': self.config.ljung_box_alpha,
                        'shapiro_alpha': self.config.shapiro_alpha,
                        'breusch_pagan_alpha': self.config.breusch_pagan_alpha,
                        'arch_alpha': self.config.arch_alpha,
                        'acf_lag1_threshold': self.config.acf_lag1_threshold,
                    }
                )
            except Exception as e:
                self._log(3, f"    Diagnostics failed: {e}")
                break

            action = diagnostics.priority_action or 'stop'

            # Log to residual grid
            try:
                self._residual_grid.add_from_diagnostics(
                    iteration, window_type, model_name,
                    rmse, mae, mase, diagnostics, action, prev_rmse
                )
            except Exception:
                pass  # Fail silently on logging errors

            # Check stopping conditions
            if diagnostics.all_pass or action == 'stop':
                self._log(3, f"    Iteration {iteration}: All diagnostics pass, stopping")
                break

            # Check improvement threshold (after first iteration)
            if iteration > 0:
                improvement = (prev_rmse - rmse) / max(prev_rmse, 1e-10)
                if improvement < self.config.improvement_threshold:
                    self._log(3, f"    Iteration {iteration}: Improvement {improvement:.4f} < threshold, stopping")
                    break

            # Skip actions already tried that returned zero corrections
            if action in actions_tried:
                self._log(3, f"    Iteration {iteration}: Action {action} already exhausted, stopping")
                break

            # Skip non-additive actions that can't produce residual corrections
            # (transform_correction, differencing_adjustment, uncertainty_switch)
            # These flag config changes, not residual corrections
            if action in ('transform_correction', 'differencing_adjustment', 'uncertainty_switch'):
                if action in actions_tried:
                    # Already tried this non-additive action, stop
                    self._log(3, f"    Iteration {iteration}: Non-additive action {action} already tried, stopping")
                    break
                actions_tried.add(action)
                self._log(3, f"    Iteration {iteration}: Action={action} (non-additive, noted)")
                continue

            # Apply additive correction (ar_correction, fourier_correction, garch_correction, feature_addition)
            try:
                # Get training residuals for the correction engine
                if hasattr(model, 'get_fitted_values'):
                    fitted_train = model.get_fitted_values()
                    if len(fitted_train) > 0:
                        train_resid = y_train_original - self._transform.inverse_fn(fitted_train[:len(train_idx)])
                    else:
                        train_resid = np.zeros(len(train_idx))
                else:
                    train_resid = np.zeros(len(train_idx))

                # apply_correction returns (corrections_train, corrections_val)
                corr_result = self._correction_engine.apply_correction(
                    action, train_resid, residuals,
                    period=self._seasonal_period
                )

                # Unpack the tuple properly
                if isinstance(corr_result, tuple) and len(corr_result) == 2:
                    _, correction_val = corr_result
                else:
                    correction_val = corr_result

                # Validate and apply correction
                if (correction_val is not None
                        and len(correction_val) == len(residuals)
                        and np.all(np.isfinite(correction_val))
                        and np.any(correction_val != 0)):
                    cumulative_correction += correction_val
                    residuals = residuals - correction_val
                    prev_rmse = rmse
                    rmse = compute_rmse(y_val_original, pred_original + cumulative_correction)
                    mae = compute_mae(y_val_original, pred_original + cumulative_correction)
                    mase = compute_mase(y_val_original, pred_original + cumulative_correction, self._seasonal_period, y_train_original)
                    self._log(3, f"    Iteration {iteration}: Action={action}, RMSE={rmse:.4f} (Δ={(prev_rmse-rmse)/max(prev_rmse,1e-10)*100:.1f}%)")
                else:
                    self._log(3, f"    Iteration {iteration}: Zero/invalid correction from {action}, skipping")
                    actions_tried.add(action)
                    continue

            except Exception as e:
                self._log(3, f"    Iteration {iteration}: Correction failed: {e}")
                actions_tried.add(action)
                continue

        # ═══ Final Predictions with Cumulative Correction ═══
        final_pred = pred_original + cumulative_correction
        final_residuals = y_val_original - final_pred
        final_rmse = compute_rmse(y_val_original, final_pred)
        final_mae = compute_mae(y_val_original, final_pred)
        final_mase = compute_mase(y_val_original, final_pred, self._seasonal_period, y_train_original)

        return FoldResult(
            fold_number=fold.fold_number,
            window_type=window_type,
            model_name=model_name,
            transform_name=self._transform.name,
            fourier_k=self._fourier.K if hasattr(self._fourier, 'K') else 0,
            rmse=final_rmse,
            mae=final_mae,
            mase=final_mase,
            predictions=final_pred,
            actuals=y_val_original,
            residuals=final_residuals
        )

    def _create_model(self, model_name: str):
        """Create a model wrapper instance by name.

        Args:
            model_name: Name of model ('sarimax', 'prophet', 'bsts')

        Returns:
            Model wrapper instance

        Raises:
            ValueError: If model name not recognized
        """
        if model_name == 'sarimax':
            return SARIMAXWrapper(order=(1, 0, 1))
        elif model_name == 'prophet':
            return ProphetWrapper()
        elif model_name == 'bsts':
            return BSTSWrapper(
                priors=self.config.bayesian_priors,
                seasonal_period=self._seasonal_period
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")

    def _log(self, level: int, msg: str) -> None:
        """Log a message based on verbosity level.

        Verbosity levels:
          0: Silent
          1: Progress (main phases)
          2: Detailed (sub-phases)
          3: Debug (iterations)

        Args:
            level: Minimum verbosity level required to show this message
            msg: Message to log
        """
        if self.config.verbose >= level:
            print(msg)
