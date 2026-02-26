"""DiagBoostTS Configuration Module."""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple


@dataclass
class DiagBoostConfig:
    """Master configuration for DiagBoostTS engine.

    This configuration class contains all hyperparameters and settings
    required for time series forecasting with DiagBoostTS.

    Attributes:
        horizon: Number of periods to forecast ahead.
        freq: Frequency of the time series (M, W, D, Q, etc.).
        confidence_levels: List of confidence levels for prediction intervals.
        max_iterations: Maximum iterations for diagnostic-driven boosting.
        improvement_threshold: Minimum relative improvement to continue iterations.
        transformations: List of transformation methods to evaluate.
        fourier_k_range: Range of Fourier components to test.
        max_lag_candidates: Maximum number of lag candidates to evaluate.
        pacf_significance: P-value threshold for partial autocorrelation significance.
        mi_threshold_ratio: Ratio of max mutual information for lag selection.
        granger_p_threshold: P-value threshold for Granger causality tests.
        residual_feature_corr_threshold: Correlation threshold for residual features.
        cv_min_train_size: Minimum training set size for cross-validation.
        cv_n_folds: Number of folds for cross-validation.
        cv_strategy: Cross-validation strategy ('expanding', 'sliding', or 'both').
        frac_diff_min: Minimum differencing order for fractional differencing.
        frac_diff_max: Maximum differencing order for fractional differencing.
        frac_diff_step: Step size for fractional differencing grid search.
        frac_diff_weight_threshold: Threshold for weight significance in frac diff.
        adf_threshold: P-value threshold for Augmented Dickey-Fuller test.
        models: List of base models to use in ensemble.
        sarimax_p_range: Range for SARIMAX AR orders.
        sarimax_q_range: Range for SARIMAX MA orders.
        ensemble_method: Method for combining ensemble predictions.
        ensemble_correlation_threshold: Correlation threshold for model diversity.
        mcs_alpha: Significance level for model confidence set.
        stacking_alpha: Ridge regularization parameter for stacking.
        uncertainty_method: Method for uncertainty quantification.
        bayesian: Whether to use Bayesian approaches.
        bayesian_priors: Prior specifications for Bayesian models.
        bayesian_n_iter: Number of MCMC iterations for Bayesian inference.
        ljung_box_lags: Number of lags for Ljung-Box test.
        ljung_box_alpha: Significance level for Ljung-Box test.
        shapiro_alpha: Significance level for Shapiro-Wilk normality test.
        breusch_pagan_alpha: Significance level for Breusch-Pagan heteroscedasticity test.
        arch_alpha: Significance level for ARCH test.
        acf_lag1_threshold: Threshold for ACF at lag 1.
        verbose: Verbosity level (0=silent, 1=progress, 2=detailed).
        random_state: Random seed for reproducibility.
    """

    # Forecast settings
    horizon: int = 12
    freq: str = 'M'  # M, W, D, Q, etc.
    confidence_levels: List[float] = field(default_factory=lambda: [0.80, 0.95])

    # Iteration control
    max_iterations: int = 10
    improvement_threshold: float = 0.01  # 1% minimum improvement

    # Transformation grid
    transformations: List[str] = field(default_factory=lambda: [
        'none', 'log', 'sqrt', 'boxcox', 'yeojohnson'
    ])

    # Feature engineering
    fourier_k_range: List[int] = field(default_factory=lambda: [1, 2, 3])
    max_lag_candidates: int = 24
    pacf_significance: float = 0.05
    mi_threshold_ratio: float = 0.5  # Include lags with MI > 50% of max MI
    granger_p_threshold: float = 0.05
    residual_feature_corr_threshold: float = 0.15

    # Cross-validation
    cv_min_train_size: Optional[int] = None  # Auto-calculated if None
    cv_n_folds: int = 5
    cv_strategy: str = 'both'  # 'expanding', 'sliding', 'both'

    # Fractional differencing
    frac_diff_min: float = 0.0
    frac_diff_max: float = 1.0
    frac_diff_step: float = 0.05
    frac_diff_weight_threshold: float = 1e-5
    adf_threshold: float = 0.05

    # Models
    models: List[str] = field(default_factory=lambda: ['sarimax', 'prophet'])
    sarimax_p_range: List[int] = field(default_factory=lambda: [0, 1, 2, 3])
    sarimax_q_range: List[int] = field(default_factory=lambda: [0, 1, 2, 3])

    # Ensemble
    ensemble_method: str = 'horizon_weighted'  # 'inverse_rmse', 'horizon_weighted', 'stacking'
    ensemble_correlation_threshold: float = 0.8
    mcs_alpha: float = 0.10
    stacking_alpha: float = 10.0  # Ridge regularization

    # Uncertainty
    uncertainty_method: str = 'conformal'  # 'conformal', 'quantile', 'cqr'

    # Bayesian
    bayesian: bool = False
    bayesian_priors: Optional[Dict[str, Any]] = None
    bayesian_n_iter: int = 1000

    # Diagnostic thresholds
    ljung_box_lags: Optional[int] = None  # Auto if None (min(10, n//5))
    ljung_box_alpha: float = 0.05
    shapiro_alpha: float = 0.05
    breusch_pagan_alpha: float = 0.05
    arch_alpha: float = 0.05
    acf_lag1_threshold: float = 0.2

    # Verbosity
    verbose: int = 1  # 0=silent, 1=progress, 2=detailed

    # Random state
    random_state: Optional[int] = 42

    def __post_init__(self):
        """Validate configuration after initialization.

        Raises:
            ValueError: If any configuration parameter is invalid.
        """
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")

        if self.max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")

        if not 0 < self.improvement_threshold < 1:
            raise ValueError("improvement_threshold must be between 0 and 1")

        for cl in self.confidence_levels:
            if not 0 < cl < 1:
                raise ValueError(f"confidence_level {cl} must be between 0 and 1")

        if self.cv_n_folds < 2:
            raise ValueError("cv_n_folds must be >= 2")

        if not 0 <= self.frac_diff_min <= self.frac_diff_max <= 1.0:
            raise ValueError(
                "frac_diff_min and frac_diff_max must be between 0 and 1, "
                "with frac_diff_min <= frac_diff_max"
            )

        if self.frac_diff_step <= 0:
            raise ValueError("frac_diff_step must be > 0")

        if self.mcs_alpha <= 0 or self.mcs_alpha >= 1:
            raise ValueError("mcs_alpha must be between 0 and 1")

        if self.stacking_alpha <= 0:
            raise ValueError("stacking_alpha must be > 0")

        if self.verbose not in [0, 1, 2]:
            raise ValueError("verbose must be 0, 1, or 2")

    @classmethod
    def quick(cls, horizon: int = 12, freq: str = 'M') -> 'DiagBoostConfig':
        """Quick configuration for fast exploration and prototyping.

        This preset reduces computational cost by limiting iterations,
        transformations, and cross-validation folds.

        Args:
            horizon: Number of periods to forecast.
            freq: Frequency of the time series.

        Returns:
            DiagBoostConfig: Configuration optimized for quick runs.

        Example:
            >>> config = DiagBoostConfig.quick(horizon=24, freq='D')
            >>> # Use for rapid prototyping
        """
        return cls(
            horizon=horizon,
            freq=freq,
            max_iterations=3,
            transformations=['none', 'log', 'boxcox'],
            fourier_k_range=[1, 2],
            cv_n_folds=3,
            models=['sarimax'],
            verbose=1
        )

    @classmethod
    def full(cls, horizon: int = 12, freq: str = 'M') -> 'DiagBoostConfig':
        """Full configuration for maximum accuracy and comprehensive diagnostics.

        This preset enables all advanced features including Bayesian methods,
        comprehensive cross-validation, and uncertainty quantification.

        Args:
            horizon: Number of periods to forecast.
            freq: Frequency of the time series.

        Returns:
            DiagBoostConfig: Configuration optimized for production accuracy.

        Example:
            >>> config = DiagBoostConfig.full(horizon=12, freq='M')
            >>> # Use for maximum forecast accuracy
        """
        return cls(
            horizon=horizon,
            freq=freq,
            max_iterations=10,
            bayesian=True,
            cv_n_folds=5,
            uncertainty_method='cqr',
            verbose=2
        )
